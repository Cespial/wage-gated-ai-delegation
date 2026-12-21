"""Bootstrap anidado de 4 capas (prereg §6), semilla 20261214, B = 1.000 (200 en pruebas). Cada capa se activa por separado y tiene su propio flujo
aleatorio por extracción, así que W0 y W2 (y la descomposición de varianza) usan las mismas extracciones. No abre archivos."""
import numpy as np, pandas as pd
import cost_model as CM, wd_estimands as WE, wd_inputs as WI
SEMILLA, CAPAS = 20261214, (1, 2, 3, 4)
NOMBRE_CAPA = {1: "tareas y calificadores", 2: "equivalencia SOC-ISCO", 3: "κ por clase", 4: "países"}

class Estratos:
    """Remuestreo con reemplazo dentro de estratos: devuelve cuántas veces sale cada unidad."""
    def __init__(s, g):
        s.n = len(g); s.ord = np.argsort(g, kind="stable"); _, ini, cnt = np.unique(np.asarray(g)[s.ord], return_index=True, return_counts=True); s.ini, s.tam = np.repeat(ini, cnt), np.repeat(cnt, cnt)
    def conteo(s, rng): return np.bincount(s.ord[s.ini + (rng.random(s.n) * s.tam).astype(int)], minlength=s.n)

class Bootstrap:
    def __init__(s, m, sp, dec, reglas=("W0", "W2")):
        if sp.kappa not in ("G2-1", "x3", "x10"): raise NotImplementedError("bootstrap solo con κ por clase")
        import dataclasses
        s.m, s.sp, s.dec = m, sp, dec; s.PA = {r: WE.PanelArr(m, dataclasses.replace(sp, salario=r), dec) for r in reglas}; P = next(iter(s.PA.values()))
        s.base = m.consenso(sp.panel)
        try: s.q = WE.miembros(sp.panel)
        except ValueError: raise NotImplementedError("la capa 1 remuestrea el panel de 3 o, con un calificador fallido, los 2 restantes")
        j = [WI.PANEL.index(r) for r in s.q]; s.X = m.L[:, j], m.S[:, j], m.M[:, j]
        if dec["pa4"] == "onet_soc": s.e1, s.l1 = Estratos(m.soc_t), m.t
        else:
            u, s.l1 = np.unique(m.o * m.n + m.t, return_inverse=True); s.e1 = Estratos(u // m.n)
        s.cod = pd.factorize(m.par.soc if dec["pa5_dirichlet"] == "por_soc" else m.par.isco, sort=True)[0]; s.k = np.bincount(s.cod)[s.cod]
        s.E = WE.preparar_ejecuciones(m.I["ejecuciones"], sp.exito, sp.cache, sp.costo, sp.generador, sp.config); s.umbral = WE.umbral_de(sp); s.fac = sp.precio * {"G2-1": 1, "x3": 3, "x10": 10}[sp.kappa]
        t = s.E.drop_duplicates("task_id"); s.tE = t.task_id.to_numpy(); s.e3 = Estratos(t.clase.to_numpy()); s.fE = pd.Index(s.tE).get_indexer(s.E.task_id); s.pE = np.searchsorted(m.ids, s.E.task_id); s.k0 = s._kappa(None, None)
        s.e4 = {k: (np.flatnonzero(v), Estratos(P.grupo[v])) for k, v in P.sub.items()}; s.nC = len(P.iso); s.A0 = m.matriz(*s.base, sp.dt, dec)
    def _kappa(s, filas, clase):
        E = s.E if filas is None else s.E.iloc[filas]
        if clase is not None: E = E.assign(clase=clase if filas is None else clase[filas]); E = E[E.clase.notna()]
        return (WE.kappas(E, s.umbral)[0] if len(E) else np.full(WE.NK, np.inf)) * s.fac
    def calificadores(s, rng):
        m, r = s.m, s.dec["pa3"]
        k = len(s.q)                                        # se extraen tantos calificadores como tiene el panel: 3, o 2 en la contingencia
        def une(X): (L, S, M) = X; return tuple(np.sort(x, 1)[:, 1] for x in X) if k == 3 else (L.min(1), S.mean(1), M.mean(1))      # 3: mediana con multiplicidad; 2: P04-1
        if r == "por_tarea": i = rng.integers(0, k, (m.n, k)); return une([np.take_along_axis(x, i, 1) for x in s.X])
        i = rng.integers(0, k, k)
        if r == "par_p041": return WE.panel_calificadores(m.L, m.S, m.M, [s.q[j] for j in np.unique(i)])
        return une([x[:, i] for x in s.X])
    def extraccion(s, b, capas, semilla, curva=False):
        """{regla: (estimandos, curvas por grupo, curvas por país)} de la extracción b."""
        rng = {c: np.random.default_rng([semilla, b, c]) for c in capas}; m, dec = s.m, s.dec; cons, mult = s.base, None
        if 1 in capas: cons = s.calificadores(rng[1]); mult = s.e1.conteo(rng[1])[s.l1].astype(float)
        if 2 in capas:
            g = rng[2].standard_exponential(len(s.cod)); q = (g / np.bincount(s.cod, g)[s.cod] * s.k)[m.l2par]; mult = q if mult is None else mult * q    # Dirichlet(1,...,1) relativa a 1/k
        A = s.A0 if mult is None and cons is s.base else m.matriz(*cons, s.sp.dt, dec, mult)
        cl = None
        if 1 in capas and dec["pa16"] == "reasignada": cl = np.array(WI.CLASES + (None,), dtype=object)[m.clase(cons[0], cons[2])][s.pE]
        filas = np.repeat(np.arange(len(s.E)), s.e3.conteo(rng[3])[s.fE]) if 3 in capas else None
        k = s.k0 if filas is None and cl is None else s._kappa(filas, cl); n = None
        if 4 in capas:
            if dec["pn2"] == "comun": c = np.zeros(s.nC); i, e = s.e4["todos"]; c[i] = e.conteo(rng[4]); n = {q: c * v for q, v in next(iter(s.PA.values())).sub.items()}
            else:
                n = {}
                for q, (i, e) in s.e4.items(): c = np.zeros(s.nC); c[i] = e.conteo(rng[4]); n[q] = c
        out = {}
        for r, PA in s.PA.items():
            Ac = PA.apilar(A); R = WE.evaluar(PA, Ac, np.isfinite(k), WE.v_clase(Ac, k, s.sp.s)); Rk = WE.curva(PA, Ac, s.sp.s) if curva else None
            out[r] = (WE.estimandos(R, PA, dec, n), WE.curvas_grupo(Rk, PA, dec, n) if curva else None, Rk)
        return out, k, np.ones(s.nC) if n is None else n["todos"]
    def correr(s, B, capas=CAPAS, semilla=SEMILLA, curva=False):
        """{'W0': DataFrame B x estimandos, ..., 'kappa': B x 14, 'curva_grupo'/'curva_pais': {regla: ...}}."""
        X = {r: [] for r in s.PA}; G = {r: {g: [] for g in WE.GR} for r in s.PA}; C = {r: [] for r in s.PA}; K, NP = [], []
        for b in range(B):
            o, k, n = s.extraccion(b, tuple(capas), semilla, curva); K.append(k); NP.append(n)
            for r, (e, cg, rk) in o.items():
                X[r].append(e)
                if curva:
                    C[r].append(rk.astype("float32"))
                    for g, v in cg.items(): G[r][g].append(v)
        out = {r: pd.DataFrame(v) for r, v in X.items()} | {"kappa": np.array(K)}
        if curva: out |= {"curva_grupo": {r: {g: np.array(v) for g, v in d.items()} for r, d in G.items()}, "curva_pais": {r: np.array(v) for r, v in C.items()}, "n_pais": np.array(NP)}
        return out

def varianza_por_capa(bt, B, dec, semilla=SEMILLA, total=None):
    """variance_layers.csv. 'una_cada_vez': varianza con solo esa capa activa y resto no aditivo; 'secuencial': incrementos al ir sumando capas."""
    tot = total if total is not None else bt.correr(B, CAPAS, semilla); F = []; seq = dec["pa12"] == "secuencial"
    cj = {c: CAPAS[:CAPAS.index(c) + 1] if seq else (c,) for c in CAPAS}; X = {c: tot if cj[c] == CAPAS else bt.correr(B, cj[c], semilla) for c in CAPAS}
    for r in bt.PA:
        V = {c: X[c][r].var(ddof=1) for c in CAPAS}; T = tot[r].var(ddof=1)
        for h in T.index:
            v = [V[c][h] for c in CAPAS]; v = list(np.diff([0.0] + v)) if seq else v
            F += [{"salario": r, "estimando": h, "capa": NOMBRE_CAPA[c], "varianza": x, "fraccion_del_total": x / T[h] if T[h] > 0 else np.nan, "metodo": dec["pa12"]} for c, x in zip(CAPAS, v)]
            F += [{"salario": r, "estimando": h, "capa": "resto no aditivo", "varianza": T[h] - sum(v), "fraccion_del_total": 1 - sum(v) / T[h] if T[h] > 0 else np.nan, "metodo": dec["pa12"]},
                  {"salario": r, "estimando": h, "capa": "total", "varianza": T[h], "fraccion_del_total": 1.0 if T[h] > 0 else np.nan, "metodo": dec["pa12"]}]
    return pd.DataFrame(F)

def fraccion_E_cero(X):
    """Por grupo: fracción de extracciones en que E = 0 y M no está definida (§5)."""
    return {g: float((X[f"E[{g}]"] == 0).mean()) for g in WE.GR}
