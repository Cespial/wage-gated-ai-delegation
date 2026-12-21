"""Mundos sintéticos con respuesta conocida para probar analysis/wd_*. No lee ningún archivo: países X01..., ocupaciones y tareas ficticias.
Los códigos ISCO conservan solo la forma (2 y 4 dígitos, gran grupo = primer dígito); ningún valor procede de datos reales."""
import numpy as np, pandas as pd
import wd_inputs as WI

def consenso_de(R):
    m = R.groupby("task_id")[["level", "share", "minutes"]].median(); m.columns = ["nivel", "share", "minutos"]
    return m.assign(nivel=m.nivel.astype(int), n_calificadores=3).reset_index()

def ratings_iguales(ids, nivel, share, minutos):
    return pd.concat([pd.DataFrame({"task_id": ids, "rater": r, "level": nivel, "share": np.asarray(share, float), "minutes": np.asarray(minutos, float)}) for r in WI.PANEL], ignore_index=True)

def enlaces(pt, mapa, imputados=()):
    """pt: DataFrame (onet_soc, task_id, peso). mapa: {onet_soc: [isco4,...]} (un SOC por onet_soc). imputados: [(isco4, [donantes])]."""
    F = [(i, s, s, t, p / len(mapa[s]), len(mapa[s]), False, i) for s, t, p in pt.itertuples(index=False) for i in mapa[s]]
    L = pd.DataFrame(F, columns=["isco08", "soc", "onet_soc", "task_id", "w_ot", "k_enlaces", "imputado", "isco_origen"])
    L["w_ot"] /= L.groupby("isco08").w_ot.transform("sum")
    X = []
    for g, don in imputados:
        for d in don: z = L[L.isco08 == d].copy(); z["isco08"], z["imputado"], z["w_ot"] = g, True, z.w_ot / len(don); X.append(z)
    return pd.concat([L, *X], ignore_index=True)

def ejecuciones(S, costo, exito, hinst=60.0, rng=None):
    """4 filas por tarea. costo(clase, config) -> US$; exito(clase, config, j) -> bool, j = contador dentro de clase y configuración."""
    F, n = [], {}
    for t, k in S[S.en_300][["task_id", "clase"]].itertuples(index=False):
        for i, g in enumerate(WI.GENERADORES):
            for c in WI.CONFIGS:
                j = n[k, c] = n.get((k, c), -1) + 1; ok = bool(exito(k, c, j))
                x = costo(k, c) * (1 if rng is None else rng.lognormal(0, .4)); h = hinst * (1 if rng is None else rng.lognormal(0, .4))
                F.append(dict(task_id=t, clase=k, generador=g, instancia=i + 1, config=c, costo_bruto_1h=x, costo_bruto_5m=x * .9, costo_bruto_sin=x * 2, costo_neto_1h=x * .6,
                              costo_neto_5m=x * .55, costo_neto_sin=x * 1.2, checks=[ok, True], esenciales=[True, False], accept=ok, hinst_min_openai=h, hinst_min_gemma=h,
                              agoto_30min=False, entrega_ausente=False, excluida=False, intentos=1))
    return pd.DataFrame(F)

def panel(filas):
    """filas: lista de dict con iso3, grupo, isco2, w1_T y lo que no sea el valor por defecto."""
    base = dict(conjunto="estricto", origen="horario", f_tstar=False, f_lbn=False, f_inflacion50=False, f_h2a=True, f_h3c=True, w1_T_mensual=np.nan, inf=1.0, formal=1.0)
    for a in ("emp", "asal"): base |= {f"{a}_{s}": 1.0 for s in "TMF"}
    base |= {f"asal_falta_{s}": False for s in "TMF"}
    base |= {f"horas{d}_{s}": 40.0 for s in "TMF" for d in ("", "1")}
    P = pd.DataFrame([base | f for f in filas]); P["isco1"] = P.isco2.str[0]
    for s in "MF":
        if f"w1_{s}" not in P: P[f"w1_{s}"] = P.w1_T
    for s in "TMF": P[f"w1ppa_{s}"] = P[f"w1_{s}"] * 2
    if "w1_T_horario" not in P: P["w1_T_horario"] = P.w1_T
    return P

def muestra(K, N, n, mn, rng):
    """Asignación proporcional con mínimo por clase, anidada."""
    u = pd.Series(rng.random(len(K)), index=K.index); rango = u.groupby(K.clase).rank().astype(int) - 1; sz = K.clase.value_counts().sort_index()
    def asig(T):
        a = np.minimum(sz, mn); r = max(min(T, sz.sum()) - a.sum(), 0); x = (sz - a) * r / max((sz - a).sum(), 1); f = np.floor(x).astype(int); a = a + f
        for c in (x - f).sort_values(ascending=False).index[:int(r - f.sum())]: a[c] += 1
        return a
    A, a = asig(N), asig(n); S = K.assign(en_300=(rango < K.clase.map(a)).to_numpy())
    return S[(rango < K.clase.map(A)).to_numpy()].reset_index(drop=True)

ANCLA = {"bajo": .8, "medio_bajo": 2.5, "medio_alto": 6, "alto": 28}   # escala inventada

def mundo(semilla=0, n_soc=40, t_soc=12, sub=2, isco4=2, paises=None, oficial=False, ruido=1, costo=None, exito=None, k_max=3, n_muestra=(120, 60, 2), fallido=None):
    """Mundo aleatorio con las tablas de WI.COLS. oficial=True: tamaños oficiales de WI (18.796 tareas, 88 países, 46/85/66, 1.200 ejecuciones).
    fallido: clases y muestra salen del consenso de los otros dos calificadores (contingencia del prereg §6)."""
    g = np.random.default_rng([semilla, 77])
    if oficial: n_soc, paises, n_muestra = 900, WI.PARTICION, (1200, 300, 12)
    paises = paises or {"bajo": 3, "medio_bajo": 4, "medio_alto": 4, "alto": 5}
    i2 = [f"{a}{b}" for a in range(1, 10) for b in range(1, sub + 1)]; i4 = [f"{o}{c}1" for o in i2 for c in range(1, isco4 + 1)]
    n = 18796 if oficial else n_soc * t_soc; ids = np.arange(900001, 900001 + n); us = [f"S{j:04d}" for j in range(n_soc)]; soc = np.array(us)[np.arange(n) % n_soc]
    base = g.choice([0, 1, 2, 3], n, p=[.15, .25, .4, .2]); sh, mi = np.round(np.clip(base * 25 + g.normal(10, 12, n), 0, 100)), np.round(g.lognormal(4.3, .9, n)) + 1
    R = pd.concat([pd.DataFrame({"task_id": ids, "rater": r, "level": np.clip(base + (g.random(n) < .2 * ruido) * g.choice([-1, 1], n), 0, 3),
                                 "share": np.clip(np.round(sh + ruido * g.normal(0, 8, n)), 0, 100), "minutes": np.round(mi * np.exp(ruido * g.normal(0, .3, n))) + 1.0}) for r in WI.PANEL], ignore_index=True)
    C = consenso_de(R); X = pd.DataFrame({"task_id": ids, "onet_soc": soc, "tipo_actividad": g.choice(WI.TIPOS, n)})
    imp = [(i4[1], [i4[0]]), (i4[-1], [i4[-2], i4[-3]])]; don = [x for x in i4 if x not in dict(imp)]; assert n_soc >= len(don)
    mapa = {s: sorted({don[j % len(don)], *(str(q) for q in g.choice(don, g.integers(0, k_max), replace=False))}) for j, s in enumerate(us)}
    L = enlaces(pd.DataFrame({"s": soc, "t": ids, "p": g.gamma(2, 1, n)}), mapa, imp)
    P2 = WI.consenso_primario({"consenso": C, "ratings": R}, fallido); K = P2[P2.nivel >= 2].merge(X, on="task_id"); K["clase"] = WI.asignar_clase(K.nivel, K.minutos, K.tipo_actividad, WI.cortes_tercil(K)); S = muestra(K, *n_muestra, g)
    ck = {(k, c): x * (1 if c == WI.CONFIGS[0] else 4) for k, x in zip(WI.CLASES, np.geomspace(.3, 30, 14)) for c in WI.CONFIGS}
    J = ejecuciones(S, costo or (lambda k, c: ck[k, c]), exito or (lambda k, c, j: g.random() < .75), rng=g)
    F, cc = [], 0; h2a = WI.PARTICION_H2A if oficial else {a: max(1, b - 1) for a, b in paises.items()}; nh3 = WI.N_H3C if oficial else sum(paises.values()) - 1
    for gr in WI.GRUPOS:
        for j in range(paises[gr]):
            cc += 1; y = ANCLA[gr] * g.lognormal(0, .35); w1 = {a: y * 2.2 ** ((9 - a) / 4) * g.lognormal(0, .1) for a in range(1, 10)}; dif = {a: g.uniform(.8, 1) for a in w1}
            mes = gr == "alto" and j < (WI.N_PAISES - WI.N_HORARIO if oficial else 1)
            for o in i2:
                a = int(o[0]); m, f = g.gamma(2, 50, 2); em, ef = m * g.uniform(1, 2), f * g.uniform(1, 2); inf = (em + ef) * g.uniform(.05, .9)
                F.append(dict(iso3=f"X{cc:02d}", grupo=gr, isco2=o, asal_M=m, asal_F=f, asal_T=m + f, emp_M=em, emp_F=ef, emp_T=em + ef, inf=inf, formal=em + ef - inf,
                              horas_M=g.uniform(35, 50), horas_F=g.uniform(30, 45), horas_T=g.uniform(32, 48), w1_T=w1[a], w1_M=w1[a] * 1.05, w1_F=w1[a] * dif[a],
                              origen="mensual/horas" if mes else "horario", f_h2a=j < h2a[gr], f_h3c=cc <= nh3, f_tstar=gr == "bajo" and j == 0, f_inflacion50=gr == "medio_bajo" and j == 0,
                              w1_T_mensual=w1[a] * 1.1 if j % 2 or mes else np.nan, w1_T_horario=np.nan if mes else w1[a]))
    P = panel(F); q = P[P.iso3.isin(["X02", "X05"])].copy(); q["iso3"] += "B"; q["conjunto"] = "solo_anyyear"
    u = P[P.iso3.isin(["X03", "X06"])]; ag = {c: "first" if c.startswith("asal_falta_") else "sum" if c.startswith(("emp_", "asal_")) or c in ("inf", "formal") else "first" for c in u.columns if c not in ("iso3", "isco1")}
    u = u.groupby(["iso3", "isco1"]).agg(ag).reset_index(); u["isco2"] = u.isco1 + "_"; u["iso3"] += "U"; u["conjunto"] = "un_digito"
    W4 = pd.DataFrame({"isco08": i4}); W4["isco2"], W4["isco1"] = W4.isco08.str[:2], W4.isco08.str[0]; W4["w_equal"], W4["w_oes_us"], W4["w_geih_co"] = 1.0, g.gamma(2, 1, len(i4)), g.gamma(2, 1, len(i4))
    W4.loc[W4.isco2 == i2[2], "w_geih_co"] = 0.0      # subgrupo sin peso: respaldo de pesos iguales
    O = pd.DataFrame({"isco2": i2, "isco1": [x[0] for x in i2], "r": np.exp(g.normal(0, .2, len(i2)))})
    adi = C[["task_id", "nivel", "share", "minutos"]].copy(); adi["share"] = (adi.share * .9).round(); adi["nivel"] = np.maximum(adi.nivel - (g.random(n) < .1), 0)
    g2 = np.random.default_rng([semilla, 78]); hk = C[["task_id", "nivel", "share", "minutos"]].copy(); hk["nivel"] = np.maximum(hk.nivel - (g2.random(n) < .15), 0); hk["share"] = (hk.share * .95).round(); hk = hk.iloc[3:].reset_index(drop=True)   # 3 tareas sin calificación válida
    return {"consenso": C, "ratings": R, "tareas_meta": X, "clases": K, "muestra": S, "enlaces": L, "ejecuciones": J, "panel": pd.concat([P, q, u], ignore_index=True), "pesos4": W4, "oews": O, "adi": adi, "haiku": hk}

def mundo_mano(inf_clase=False):
    """2 países x 2 ocupaciones x 4 tareas. Ocupación 11 (tareas 1-2, peso 0,5 c/u): t1 L2 a=0,8; t2 L1 a=0,5 -> d=0.
    Ocupación 91 (tareas 3-4, pesos 0,75 y 0,25): t3 L3 a=1; t4 L2 a=0,4. κ = 7 US$/h en todas las clases (o infinito en L3 con inf_clase).
    Umbral: 0,7 W en L2 y 0,9 W en L3. X01: W = 12 y 5; X02: W = 50 y 8."""
    ids = np.array([1, 2, 3, 4]); R = ratings_iguales(ids, [2, 1, 3, 2], [80, 50, 100, 40], [10, 10, 10, 10]); C = consenso_de(R)
    X = pd.DataFrame({"task_id": ids, "onet_soc": ["A", "A", "B", "B"], "tipo_actividad": WI.TIPOS[0]})
    K = C[C.nivel >= 2].merge(X, on="task_id"); K["clase"] = WI.asignar_clase(K.nivel, K.minutos, K.tipo_actividad, WI.cortes_tercil(K))
    S = K.assign(en_300=True); L = enlaces(pd.DataFrame({"s": ["A", "A", "B", "B"], "t": ids, "p": [1., 1., 3., 1.]}), {"A": ["1111"], "B": ["9111"]})
    J = ejecuciones(S, lambda k, c: 7.0 if c == WI.CONFIGS[0] else 20.0, lambda k, c, j: not (inf_clase and k.startswith("L3")))
    F = [dict(iso3="X01", grupo="bajo", isco2="11", w1_T=12.0, asal_T=100.0), dict(iso3="X01", grupo="bajo", isco2="91", w1_T=5.0, asal_T=300.0),
         dict(iso3="X02", grupo="alto", isco2="11", w1_T=50.0, asal_T=200.0), dict(iso3="X02", grupo="alto", isco2="91", w1_T=8.0, asal_T=200.0)]
    W4 = pd.DataFrame({"isco08": ["1111", "9111"], "isco2": ["11", "91"], "isco1": ["1", "9"], "w_equal": 1.0, "w_oes_us": 1.0, "w_geih_co": 1.0}); O = pd.DataFrame({"isco2": ["11", "91"], "isco1": ["1", "9"], "r": 1.0})
    return {"consenso": C, "ratings": R, "tareas_meta": X, "clases": K, "muestra": S, "enlaces": L, "ejecuciones": J, "panel": panel(F), "pesos4": W4, "oews": O}

def celdas_b(semilla=0, trimestres=2, replicas=20, ocupaciones=("11", "12", "41", "91")):
    """Celdas del Nivel B: país ficticio, isco2 x formal x sexo x edad x trimestre, con pesos réplica."""
    g = np.random.default_rng([semilla, 5]); F = []
    for q in range(trimestres):
        for o in ocupaciones:
            for f in (True, False):
                for s in "MF":
                    for e in ("15-29", "30-34", "35-54"):
                        x = g.gamma(2, 50); c = dict(pais="X01", trimestre=f"T{q + 1}", isco2=o, formal=f, sexo=s, edad=e, empleo=x, ingreso_h=(6 if f else 2) * g.lognormal(0, .5))
                        F.append(c | {f"empleo_rep_{r}": x * g.uniform(.9, 1.1) for r in range(replicas)})
    return pd.DataFrame(F)
