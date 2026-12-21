"""Pruebas sintéticas 1-15 del plan 05 §5 y 16-22 de las correcciones de la revisión 05 (H1-H15) y 23-26 de la revisión 06 (N1-N9), y 27-28 de la revisión 08 (04d, conteos y sensibilidad de H3), y 29-30 de la corrección de salarios del 21 dic 2026 (moneda de ILOSTAT, exclusión de Madagascar y sensibilidad x 1.000). Ningún salario, calificación ni país real. Los valores de las decisiones pendientes son VALORES DE PRUEBA.
Uso: .venv/bin/python -I analysis/test_wd_analysis.py [números de prueba]      (sin números: todas)
Escribe solo en outputs/runs/prep_analysis/ (temporales, que borra). No ejecuta wd_run.py --oficial ni 04c/04d con datos reales."""
import sys; sys.dont_write_bytecode = True
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, f"{ROOT}/analysis")
import contextlib, dataclasses, importlib.util, io, json, shutil, subprocess, tempfile, time, zlib
import numpy as np, pandas as pd
import cost_model as CM, wd_inputs as WI, wd_synth as SY, wd_estimands as WE, wd_inference as INF, wd_bootstrap as BT, wd_specs as SP, wd_level_b as LB
def cargar(n, f): s = importlib.util.spec_from_file_location(n, f"{ROOT}/{f}"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
PREP = WI.DIR_PRUEBA; DEC = WI.VALORES_PRUEBA | {"pn6": "todo_o_nada", "pn7": "excluir"}; PN = ["--pn6", "todo_o_nada", "--pn7", "excluir"]   # PN-6 y PN-7: valores arbitrarios de prueba, no son una propuesta
R = dataclasses.replace; H6 = list(INF.FAMILIA); TMP = None; n_ok = 0
def con(**k): return DEC | k
def azar(*a): return zlib.crc32(repr(a).encode())      # determinista entre procesos (hash() de texto no lo es)
def ok(c, msg):
    global n_ok
    if not bool(c): raise AssertionError(msg)
    n_ok += 1
def cerca(a, b, msg, tol=1e-10): ok(np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0, equal_nan=True), f"{msg}: {a} != {b}")
def rechaza(f, trozo, exc=WI.Rechazo):
    try: f()
    except exc as ex: ok(trozo in str(ex), f"motivo inesperado: {ex}")
    else: raise AssertionError(f"debió rechazar: {trozo}")

def directo(I, sp=WE.S0):
    """Camino directo: tarea a tarea, país a país, con cost_model.capacidad_salario y pesos w_ot explícitos. Solo S0/W0/W2 y κ por clase."""
    C = I["consenso"].set_index("task_id"); X = I["tareas_meta"].set_index("task_id").tipo_actividad.reindex(C.index); C["clase"] = WI.asignar_clase(C.nivel, C.minutos, X, WI.cortes_tercil(I["clases"]))
    J = I["ejecuciones"]; E = pd.DataFrame({"clase": J.clase, "config": J.config, "costo": J.costo_bruto_1h, "exito": [CM.exito(a, b, c) for a, b, c in zip(J.checks, J.esenciales, J.accept)], "h_inst": CM.h_inst(J.hinst_min_openai, J.hinst_min_gemma)})
    k = CM.elegir_config(CM.kappa_clase(E)).set_index("clase").kappa; L = I["enlaces"].groupby(["isco08", "task_id"], as_index=False).w_ot.sum(); W4 = I["pesos4"]; P = I["panel"]; P = P[P.conjunto == "estricto"]; r = I["oews"].set_index("isco2").r; out = {}
    for c, Q in P.groupby("iso3"):
        w4 = W4.assign(v=W4.w_oes_us if Q.grupo.iat[0] == "alto" else W4.w_geih_co); s = w4.groupby("isco2").v.transform("sum"); w4["v"] = np.where(s > 0, w4.v / s.where(s > 0, 1), 1 / w4.groupby("isco2").v.transform("size"))
        Z = Q[["isco2", "isco1", "asal_T", "w1_T"]].copy()
        if sp.salario == "W2":
            Z["r"] = np.where(Z.isco1 == "6", 1.0, Z.isco2.map(r)); n = (Z.r * Z.asal_T).groupby(Z.isco1).transform("sum") / Z.asal_T.groupby(Z.isco1).transform("sum"); Z["w1_T"] *= Z.r / n
        F = L.merge(w4[["isco08", "isco2", "v"]], on="isco08").merge(Z, on="isco2").merge(C, left_on="task_id", right_index=True); w = F.w_ot * F.v * F.asal_T / Q.asal_T.sum()
        d = np.where(F.nivel >= 2, F.share / 100, 0); kt = F.clase.map(k).astype(float).fillna(np.inf).to_numpy(); via = CM.viable(kt, F.w1_T, F.nivel, sp.s)
        out[c] = CM.capacidad_salario(w, d, kt, via) | {"D": float((w * d).sum()), "curva": CM.curva_absoluta(w[d > 0], d[d > 0], F.w1_T[d > 0], F.nivel[d > 0], s=sp.s)}
    return out

def mundo_dos(filas, a=(80, 20), costo=1.0):
    """Dos ocupaciones de una tarea L2 cada una (a_11 = 0,8; a_91 = 0,2), una sola clase con κ = costo. Brechas en forma cerrada."""
    ids = np.array([1, 2]); Rr = SY.ratings_iguales(ids, [2, 2], a, [10, 10]); C = SY.consenso_de(Rr); X = pd.DataFrame({"task_id": ids, "onet_soc": ["A", "B"], "tipo_actividad": WI.TIPOS[0]}); K = C.merge(X, on="task_id"); K["clase"] = "L2_T1_" + WI.TIPOS[0]
    S = K.assign(en_300=True); W4 = pd.DataFrame({"isco08": ["1111", "9111"], "isco2": ["11", "91"], "isco1": ["1", "9"], "w_equal": 1.0, "w_oes_us": 1.0, "w_geih_co": 1.0})
    return {"consenso": C, "ratings": Rr, "tareas_meta": X, "clases": K, "muestra": S, "enlaces": SY.enlaces(pd.DataFrame({"s": ["A", "B"], "t": ids, "p": 1.0}), {"A": ["1111"], "B": ["9111"]}),
            "ejecuciones": SY.ejecuciones(S, lambda k, c: costo if c == WI.CONFIGS[0] else 9 * costo, lambda k, c, j: True), "panel": SY.panel(filas), "pesos4": W4, "oews": pd.DataFrame({"isco2": ["11", "91"], "isco1": ["1", "9"], "r": 1.0})}
def pais(i, g, F=.5, M=.5, inf=.5, formal=.5, w=(10, 10), wF=None, wM=None, T=None, **k):
    """F, M, inf, formal: proporción del grupo en la ocupación 11. w: salario en (11, 91)."""
    T = (F + M) / 2 if T is None else T; par = lambda p: (100 * p, 100 * (1 - p)); o = []
    for j, oc in enumerate(("11", "91")): o.append(dict(iso3=i, grupo=g, isco2=oc, asal_F=par(F)[j], asal_M=par(M)[j], asal_T=2 * par(T)[j], emp_T=2 * par(T)[j], inf=par(inf)[j], formal=par(formal)[j], w1_T=w[j], w1_F=(wF or w)[j], w1_M=(wM or w)[j], **k))
    return o

def t01():
    """mundo a mano: D, V, R, E, M"""
    I = SY.mundo_mano(); ok(WI.validar(I, False) == [], WI.validar(I, False)); m = WE.Motor(I); x = WE.punto(m, WE.S0, DEC); p = x["pais"]
    cerca(p["D_T"], [.7375, .625], "D"); cerca(p["R_T"], [.1 / .7375, .575 / .625], "R"); cerca(p["E_T"], [1, 1], "E"); cerca(p["M_T"], p["R_T"], "M=R si E=1"); cerca(x["est"]["H1b"], .575 / .625 - .1 / .7375, "H1b")
    p = WE.punto(WE.Motor(SY.mundo_mano(inf_clase=True)), WE.S0, DEC)["pais"]; cerca(p["E_T"], [.175 / .7375, .4], "E con L3 sin configuración"); cerca(p["R_T"], [.1 / .7375, .32], "R"); cerca(p["M_T"], [.1 / .175, .8], "M")

def t02():
    """curva D4: escalón, κ* exacto, monotonía, igualdad con curva_absoluta"""
    m = WE.Motor(mundo_dos(pais("X01", "bajo", w=(10, 10)) + pais("X02", "alto", w=(10, 10)))); PA = WE.PanelArr(m, WE.S0, DEC); Ac = PA.apilar(m.matriz(*m.consenso("panel3"), "primaria", DEC)); K = WE.curva(PA, Ac)
    g = CM.REJILLA_D4; cerca(K, np.tile((g < 7).astype(float), (2, 1)), "escalón en 0,7·W")
    for q in WE.QS: cerca(WE.kappa_estrella(K, q), [g[g < 7].max()] * 2, "κ*")
    for s in range(3):
        I = SY.mundo(s); m = WE.Motor(I); PA = WE.PanelArr(m, WE.S0, DEC); Ac = PA.apilar(m.matriz(*m.consenso("panel3"), "primaria", DEC)); K = WE.curva(PA, Ac); D = directo(I)
        ok((np.diff(K, axis=1) <= 1e-12).all() and K.shape == (len(PA.iso), 81), "R no creciente en κ"); cerca(K, [D[c]["curva"].R for c in PA.iso], "curva = curva_absoluta")
        for q in WE.QS: cerca(WE.kappa_estrella(K, q), [CM.kappa_estrella(D[c]["curva"], q) for c in PA.iso], "κ* = kappa_estrella")
        z = WE.curvas_grupo(K, PA, DEC)["bajo+medio_bajo"]; cerca(z, K[np.isin(PA.grupo, WE.BAJOS)].mean(0), "curva de grupo = media simple")
    ok(np.isnan(WE.kappa_estrella(np.full(81, .1), .5))[0], "κ* sin valor si R nunca llega a q")
    K5 = WE.curva(PA, PA.apilar(m.matriz(*m.consenso("panel3"), "a_sin_umbral", DEC)), .10); D = WE.punto(m, R(WE.S0, dt="a_sin_umbral"), DEC)["Ac"]; sub = (PA.e["T"] * D[..., WE.SUB]).sum(1) / (PA.e["T"] * D.sum(-1)).sum(1)
    ok((K5[:, 0] <= 1 - sub + 1e-12).all() and (sub > 0).all(), "tareas < L2 nunca viables, tampoco con s uniforme")

def t03():
    """camino rápido = camino directo en 200 mundos"""
    for s in range(200):
        I = SY.mundo(s, n_soc=34, t_soc=5, paises={"bajo": 1, "medio_bajo": 1, "medio_alto": 1, "alto": 1}, exito=lambda k, c, j, s=s: azar(k, c, j, s) % 10 < 6, n_muestra=(60, 40, 2)); sp = R(WE.S0, salario=("W0", "W2")[s % 2], s=(None, .2)[s // 2 % 2])
        x = WE.punto(WE.Motor(I), sp, DEC); D = directo(I, sp)
        for a in "DREM": cerca(x["pais"][f"{a}_T"], [D[c][a] for c in x["PA"].iso], f"mundo {s}, {a}", 1e-9)
    I = SY.mundo(1); m = WE.Motor(I); ok(WI.validar(I, False) == [], WI.validar(I, False))
    a, b = WE.punto(m, WE.S0, DEC), WE.punto(m, WE.S0, DEC); PA = a["PA"]; n, sh, mi = m.consenso("panel3"); d = WE.d_tarea(n, sh, "primaria", "no_viables"); kt = np.append(b["kappa"], np.inf)[m.clase(n, mi)]   # el camino por tarea, con κ de clase, da lo mismo
    q = WE.evaluar(PA, a["Ac"], np.isfinite(a["kappa"]), WE.v_tarea(m, PA, kt, d, n, None))
    for k in ("R_T", "R_F", "R_Mcom", "M_M"): cerca(q[k], a["pais"][k], f"v_tarea = v_clase ({k})")

def t04():
    """brechas plantadas en forma cerrada y mundo nulo"""
    # κ = 1 y s = 0,30: viable si W > 1/0,7 = 1,43. D_g = 0,8 p + 0,2 (1 - p) = 0,2 + 0,6 p. Salario (10, 1): solo es viable la ocupación 11.
    F = pais("X01", "bajo", F=.5, M=.4, inf=.2, formal=.6, w=(10, 1)) + pais("X02", "medio_bajo", F=.6, M=.5, inf=.2, formal=.6, w=(10, 1)) + pais("X03", "medio_alto", F=.7, M=.4, inf=.3, formal=.7, w=(10, 10)) + pais("X04", "alto", F=.7, M=.4, inf=.3, formal=.7, w=(10, 10), wF=(10, 1))
    x = WE.punto(WE.Motor(mundo_dos(F)), WE.S0, DEC); e = x["est"]; r = lambda p: .8 * p / (.2 + .6 * p)
    cerca(e["H2a"], -.24, "H2a"); cerca(e["H3a"], .18, "H3a"); cerca(e["H3b"], .12, "H3b"); cerca(e["H3b_solo_bajo"], .12, "H3b solo bajo"); cerca(e["H1a"], (r(.45) + r(.55)) / 2, "H1a"); cerca(e["H1b"], 1 - (r(.45) + r(.55)) / 2, "H1b")
    cerca(e["H3c"], ((r(.5) - r(.4)) + (r(.6) - r(.5)) + 0 + (r(.7) - 1)) / 4, "H3c"); cerca(e["H3c_salario_comun"], ((r(.5) - r(.4)) + (r(.6) - r(.5))) / 4, "H3c con salario común"); cerca([e["H3c_E"], e["H1b_E"]], [0, 0], "E igual"); cerca(e["H3c_M"], e["H3c"], "M = R con E = 1")
    e = WE.punto(WE.Motor(mundo_dos(sum((pais(f"X{i:02d}", g) for i, g in enumerate(WI.GRUPOS * 2)), []))), WE.S0, DEC)["est"]; cerca([e[h] for h in H6[1:]], [0] * 5, "mundo nulo")
    F += pais("X05", "bajo", w=(np.nan, 10), F=.9, M=.1); x = WE.punto(WE.Motor(mundo_dos(F)), WE.S0, DEC); i = list(x["PA"].iso).index("X05"); cerca([x["pais"]["R_T"][i], x["pais"]["cob_T"][i], x["pais"]["D_T"][i]], [1, .5, .5], "gran grupo sin ingreso: fuera de R, no de D")
    y = WE.punto(WE.Motor(mundo_dos(F)), WE.S0, con(pa8="media_de_medias"))["est"]; R3 = x["pais"]["R_T"]; g = x["PA"].grupo; cerca(y["H1a"], (R3[g == "bajo"].mean() + R3[g == "medio_bajo"].mean()) / 2, "PA-8, media de medias")
    X = WE.punto(WE.Motor(SY.mundo(4)), WE.S0, con(pa6="cociente"))["est"]; cerca(X["M[alto]"], X["R[alto]"] / X["E[alto]"], "PA-6, cociente")

def t05():
    """κ infinito: R <= E, M indefinida si E = 0"""
    for s in range(5):
        x = WE.punto(WE.Motor(SY.mundo(s, exito=lambda k, c, j: azar(k, s) % 3 > 0)), WE.S0, DEC); p = x["pais"]; ok((p["R_T"] <= p["E_T"] + 1e-12).all() and (p["E_T"] < 1).any(), "R <= E < 1")
    I = SY.mundo(0, exito=lambda k, c, j: False); m = WE.Motor(I); x = WE.punto(m, WE.S0, DEC); ok((x["pais"]["E_T"] == 0).all() and np.isnan(x["pais"]["M_T"]).all() and np.isnan(x["est"]["M[alto]"]) and x["est"]["H1a"] == 0, "E = 0")
    X = BT.Bootstrap(m, WE.S0, DEC).correr(20); f = BT.fraccion_E_cero(X["W0"]); ok(all(v == 1 for v in f.values()) and X["W0"]["M[bajo]"].isna().all(), "conteo de extracciones con E = 0")

def t06():
    """p bilateral, Holm, Romano-Wolf"""
    cerca(INF.p_bilateral([-1, 1, 2, 3], 0), 2 * 2 / 5, "p a mano"); cerca(INF.p_bilateral([1, 2, 3, 4], 0), 2 / 5, "p mínimo"); cerca(INF.p_bilateral([-1, 0, 1], 0), 1, "truncado"); cerca(INF.p_bilateral([.4, .6, .7], .5), 1, "nulo 0,5")
    cerca(INF.holm([.01, .04, .03, .005]), [.03, .06, .06, .02], "Holm conocido"); cerca(INF.holm([.5, .9]), [1, 1], "Holm truncado"); rechaza(lambda: INF.p_bilateral([1, np.nan], 0), "sin valor: 1 de 2")
    g = np.random.default_rng(3); Z = g.normal(size=(999, 1)); e = np.array([.5, 2.5, -3.2, .1])
    for met in ("estudentizado", "sin_estudentizar"):
        c, a = INF.romano_wolf(e, e + g.normal(size=(999, 4)), np.zeros(4), met); ok((a >= c - 1e-12).all() and (a[[2, 1, 0, 3]] == np.maximum.accumulate(a[[2, 1, 0, 3]])).all(), "ajustados >= crudos y monótonos")
        c, a = INF.romano_wolf(e, e + Z @ np.ones((1, 4)), np.zeros(4), met); cerca(a, c, "correlación perfecta: ajustados = crudos")
    c, a = INF.romano_wolf([2.0, 0.0], np.array([[2.0, 0.0]] * 9), [0, 0], "estudentizado"); cerca(a, [.1, 1], "varianza cero")

def t07():
    """veredictos §7 y regla nula"""
    V = INF.veredicto; ok(V("H1a", .1, .4, .2, .3, (.2, .45)) == ("apoyada", ""), "H1a apoyada"); v = V("H1a", .1, .4, .2, .3, (.3, .7)); ok(v[0] == "apoyada" and "límite de capacidad" in v[1], "H1a por capacidad")
    ok(V("H1a", .6, .8, .7, .7, (0, 1))[0] == "refutada" and V("H1a", .4, .6, .5, .5, (0, 1))[0] == "indeterminada", "H1a tres salidas")
    for h in H6[1:]:
        d = WE.DIREC[h]; a = sorted((.1 * d, .3 * d)); c = sorted((-.1 * d, -.3 * d)); ok(V(h, *a, .2 * d, .1 * d)[0] == "apoyada" and V(h, *c, -.2 * d, -.1 * d)[0] == "refutada" and V(h, -.1, .1, 0, 0)[0] == "indeterminada", h); ok(V(h, *a, .2 * d, -.1 * d)[0] == "no apoyada", "signo distinto en W2")
    g = np.random.default_rng(0); est = {"H1a": .2, "H1b": .5, "H2a": -.1, "H3a": .1, "H3b": .0, "H3c": -.1, "M[bajo+medio_bajo]": .3}; X = pd.DataFrame({k: v + g.normal(0, .01, 500) for k, v in est.items()}); T = INF.familia(est, X, est, X, DEC).set_index("hipotesis")
    ok(T.veredicto.drop("H3b").eq("apoyada").all() and T.veredicto["H3b"] == "indeterminada" and not T.lenguaje_confirmatorio["H3b"] and T.lenguaje_confirmatorio.drop("H3b").all() and (T.p_holm >= T.p).all(), "familia"); ok(list(T.index) == H6 and set(T.rotulo[T.rotulo != ""].index) == {"H2a", "H3a"}, "familia de 6 y rótulos")
    M = {f"M[{q}]": .95 for q in WE.GR}; X = pd.DataFrame({k: v + g.normal(0, .04, 500) for k, v in M.items()}); ok(INF.regla_nula(M, X, DEC).la_puerta_no_muerde.all() and len(INF.regla_nula(M, X, DEC)) == 4, "regla nula puntual")
    ok(not INF.regla_nula(M, X, con(pa7_criterio="ic_inferior")).la_puerta_no_muerde.any() and len(INF.regla_nula(M, X, con(pa7_grupos="dos"))) == 2, "regla nula con IC"); ok(not INF.regla_nula(M | {"M[bajo]": .8}, X, DEC).la_puerta_no_muerde.any(), "un grupo bajo 0,9")

def t08():
    """bootstrap: determinismo, capas degeneradas, desviación analítica, reelección de configuración"""
    I = SY.mundo(2); m = WE.Motor(I); bt = BT.Bootstrap(m, WE.S0, DEC); a, b = bt.correr(8, curva=True), bt.correr(8, curva=True); ok(a["W0"].equals(b["W0"]) and a["W2"].equals(b["W2"]) and np.array_equal(a["curva_pais"]["W0"], b["curva_pais"]["W0"]), "determinismo"); ok(not a["W0"].equals(bt.correr(8, semilla=1)["W0"]), "semilla")
    cerca(a["W0"].iloc[:5], bt.correr(5)["W0"], "la extracción b no depende de B"); x0 = WE.punto(m, WE.S0, DEC)["est"]; cerca(bt.correr(1, ())["W0"].iloc[0], pd.Series(x0), "sin capas = estimación puntual")
    var = lambda Iz, capa, sp=WE.S0: BT.Bootstrap(WE.Motor(Iz), sp, DEC).correr(12, (capa,))["W0"][H6].std(ddof=1).max()
    J = {k: v.copy() for k, v in I.items()}; s = I["tareas_meta"].onet_soc; J["ratings"] = SY.ratings_iguales(J["consenso"].task_id, 2, 50, 100); J["consenso"] = SY.consenso_de(J["ratings"]); J["tareas_meta"]["tipo_actividad"] = WI.TIPOS[0]; J["clases"] = J["consenso"].merge(J["tareas_meta"], on="task_id"); J["clases"]["clase"] = "L2_T1_" + WI.TIPOS[0]
    ok(var(J, 1) < 1e-12 and var(I, 1) > 1e-4, "capa 1 degenerada: tareas y calificadores idénticos"); J = SY.mundo(2, k_max=1); ok(J["enlaces"].k_enlaces.eq(1).all() and var(J, 2) < 1e-12 and var(I, 2) > 1e-5, "capa 2 degenerada: k = 1")
    J = dict(I); J["ejecuciones"] = SY.ejecuciones(I["muestra"], lambda k, c: 1.0, lambda k, c, j: True); ok(var(J, 3) < 1e-12 and var(I, 3) > 1e-4, "capa 3 degenerada: ejecuciones idénticas")
    J = mundo_dos(sum((pais(f"X{i:02d}", g, F=.7 if g in WE.ALTOS else .6, M=.4, w=(10, 1 if g in WE.BAJOS else 10)) for i, g in enumerate(WI.GRUPOS * 3)), [])); ok(var(J, 4) < 1e-12 and var(I, 4) > 1e-4, "capa 4 degenerada: países idénticos dentro del grupo")
    X = BT.Bootstrap(WE.Motor(SY.mundo(5, n_soc=34, t_soc=3, paises={"bajo": 2, "medio_bajo": 2, "medio_alto": 2, "alto": 8}, n_muestra=(40, 30, 1))), WE.S0, DEC); z = WE.punto(X.m, WE.S0, DEC); r = z["pais"]["D_T"][z["PA"].grupo == "alto"]; d = X.correr(2000, (4,))["W0"]["D[alto]"]
    ok(abs(d.std() / (r.std() / np.sqrt(len(r))) - 1) < .06 and abs(d.mean() - r.mean()) < 4 * d.std() / np.sqrt(2000), "capa 4: desviación analítica de la media de países")
    # una clase con dos configuraciones casi empatadas: la elegida cambia entre extracciones y κ toma ambos regímenes; κ siempre es el menor elegible
    E = bt.E; kl = WI.CLASES[0]; g = np.random.default_rng(0); t = np.unique(E.task_id[E.clase == kl]); ok(len(t) >= 2, "clase con tareas"); q = pd.DataFrame([dict(task_id=i, clase=kl, config=c, generador="", costo=1 + g.normal(0, .3), exito=True, h_inst=1.0) for i in range(12) for c in WI.CONFIGS for _ in range(2)])
    el = set(); bt2 = BT.Bootstrap(m, WE.S0, DEC); bt2.E = q; bt2.e3 = BT.Estratos(np.array([kl] * 12)); bt2.fE = q.task_id.to_numpy()
    for j in range(60): f = np.repeat(np.arange(len(q)), bt2.e3.conteo(np.random.default_rng(j))[bt2.fE]); k, kc, e = WE.kappas(q.iloc[f]); el.add(e.config.iat[0]); ok(len(f) == len(q) and abs(k[0] - kc.kappa.min()) < 1e-12, "tareas completas y menor κ elegible")
    ok(el == set(WI.CONFIGS), "la configuración elegida cambia entre extracciones")
    for d in (dict(pa3="par_p041"), dict(pa3="por_tarea"), dict(pa4="isco4"), dict(pa5_dirichlet="por_isco"), dict(pa16="reasignada"), dict(pn2="por_muestra"), dict(pa10="simple")): z = BT.Bootstrap(m, WE.S0, con(**d)).correr(4)["W0"]; ok(z[H6].notna().all().all(), f"opción {d}")
    for met in WI.DECISIONES["pa12"][1]:
        V = BT.varianza_por_capa(BT.Bootstrap(WE.Motor(SY.mundo(2, n_soc=34, t_soc=4)), WE.S0, DEC), 10, con(pa12=met)); w = V[V.estimando == "H1a"].pivot(index="salario", columns="capa", values="varianza"); cerca(w.drop(columns="total").sum(axis=1), w.total, "la descomposición suma el total"); ok(met != "secuencial" or abs(w["resto no aditivo"]).max() < 1e-15, "secuencial sin resto")

def t09():
    """curva de especificaciones: monotonías, S0 y número de filas"""
    m = WE.Motor(SY.mundo(3)); T = SP.curva_especificaciones(m, DEC); ok(len(T) == SP.N_FILAS == 1 + len(SP.EJES) + 1200, f"filas {len(T)}"); e = lambda n, b="eje": T[(T.bloque == b) & (T.etiqueta == n)].iloc[0]; s0 = T.iloc[0]; x = WE.punto(m, WE.S0, DEC)["est"]
    cerca([s0[c] for c in SP.COLS], [x[c] for c in SP.COLS], "fila S0 = resultado principal"); n0 = e("primaria|s=None|W0|G2-1|panel3", "nucleo"); cerca([n0[c] for c in SP.COLS], [x[c] for c in SP.COLS], "S0 dentro del núcleo"); r = [f"R[{g}]" for g in WE.GR]; a = lambda f: f[r].to_numpy(float)
    ok((a(e("x0.5")) >= a(s0) - 1e-12).all() and (a(e("x0.1")) >= a(e("x0.5")) - 1e-12).all(), "menor precio no baja R"); ok((a(e("x3")) <= a(s0) + 1e-12).all() and (a(e("x10")) <= a(e("x3")) + 1e-12).all() and (a(e("por_a")) <= a(s0) + 1e-12).all(), "mayor κ no sube R")
    u = [a(e(f"uniforme {s:.2f}")) for s in SP.SS[1:]]; ok(all((y <= z + 1e-12).all() for z, y in zip(u, u[1:])), "mayor s no sube R"); ok((a(e("PPA")) >= a(s0) - 1e-12).all(), "salario mayor no baja R"); ok(a(e("x0.1")).sum() > a(s0).sum() > a(e("x10")).sum(), "los ejes sí mueven R")
    nd = T[T.estado != "ok"]; ok(set(nd.etiqueta) == {"ESCO"}, set(nd.etiqueta)); ok(e("98 (retroceso de año)").n_paises == s0.n_paises + 2 == e("con 1 dígito").n_paises and e("solo origen horario").n_paises == s0.n_paises - 1, "conjuntos de países")
    ok((T[T.estado == "ok"][r].to_numpy(float) <= T[T.estado == "ok"][[c.replace("R[", "E[") for c in r]].to_numpy(float) + 1e-12).all(), "R <= E en toda la curva"); z = SP.robustez(T); ok(all((v.etiqueta.iat[0] == "S0") for v in z.values()) and "definición nacional" in set(z["poblacion"].etiqueta), "robustez"); ok(len(SP.origen_ingreso(m, DEC)) > 0, "origen del ingreso")
    # v0 a mano: κ_t = c/(a h), c = costo medio / tasa = 1, a = 0,8 / 0,2, h = 10/60 -> 7,5 y 30; umbral 0,7·20 = 14
    p = WE.punto(WE.Motor(mundo_dos(pais("X01", "bajo", w=(20, 20)))), R(WE.S0, kappa="v0"), DEC)["pais"]; cerca(p["R_T"], [.8], "v0 a mano")
    p = WE.punto(WE.Motor(mundo_dos(pais("X01", "bajo", w=(5, 5)))), R(WE.S0, kappa="por_a"), DEC)["pais"]; cerca(p["R_T"], [.8], "κ/a_t a mano (1,25 y 5 frente a 3,5)")

def t10():
    """Nivel B: descomposición, pura composición, puro salario, H2c y H4"""
    occ = np.array(["11", "12", "41", "91"], dtype=object); A = np.zeros((4, WE.NK + 1)); A[np.arange(4), [0, 1, 4, 12]] = (.8, .6, .4, .2); k = np.full(WE.NK, 2.0); C = SY.celdas_b(1); ok(LB.validar_celdas(C, occ) == [] and LB.validar_celdas(C.drop(columns="sexo"), occ), "validación de celdas")
    for met in WI.DECISIONES["pa17"][1]: r = LB.estimar(C, A, occ, k, con(pa17=met)); cerca(r["composicion"] + r["salarial"], r["V_F-V_I"], f"suma ({met})")
    u = C.assign(ingreso_h=10.0); r = LB.estimar(u, A, occ, k, DEC); cerca(r["salarial"], 0, "pura composición"); cerca(r["H2b"], 0, "todo viable: R = 1 en ambos")
    u = C.assign(empleo=1.0, ingreso_h=np.where(C.formal, 10.0, 1.0)); r = LB.estimar(u, A, occ, k, DEC); cerca([r["composicion"], r["salarial"], r["H2b"]], [0, A.sum() / 4, -1], "puro salario")
    u = u.assign(ingreso_h=np.where(C.formal, 10.0, 2.0)); r = LB.estimar(u, A, occ, k, DEC); cerca([r["H2c_0.5p"], r["H2c_0.1p"]], [1, 1], "H2c plantada"); T = LB.con_ic(C, A, occ, k, DEC, 1 / 20); ok((T.ic_lo <= T.estimacion).all() and T.rotulo.eq("exploratorio").all(), "IC con réplicas")
    f = LB.figura_h4(C, A, occ, DEC); ok(len(f) == 2 * 2 * 2 * 2 and abs(f.empleo.sum() - C.empleo[C.edad != "30-34"].sum()) < 1e-9, "figura H4"); LB.figura_h4(C, A, occ, con(pn4="mediana_empleo"))

# ---------- insumos sintéticos de 04c, 04d y 04e
def ilostat():
    """XAA: alto, horario. XBB: bajo, mensual/horas, sin tipo de cambio en T*. XCC: solo 1 dígito. XDD: sin IPC nunca."""
    F = {k: [] for k in D4.ARCH}; g = np.random.default_rng(0); I2 = [f"{a}{b}" for a in range(1, 10) for b in (1, 2)]
    def add(k, c, s, cod, y, v, cur=None): F[k].append(dict(ref_area=c, sex=f"SEX_{s}", classif1=cod, classif2=cur, time=y, obs_value=v))
    for c in ("XAA", "XBB", "XDD"):
        for s in "MF":
            for o in I2:
                for k in ("emp2", "asal2", "inf2"): add(k, c, s, f"OC2_ISCO08_{o}", 2022, {"emp2": 10, "asal2": 6, "inf2": 4}[k] * g.uniform(.5, 1.5))
        for k in ("emp2", "asal2", "inf2"):
            for o in I2: add(k, c, "T", f"OC2_ISCO08_{o}", 2022, sum(x["obs_value"] for x in F[k] if x["ref_area"] == c and x["classif1"].endswith(o)))
    for a in range(1, 10):
        for s, f in (("T", 1), ("M", 1.1), ("F", .9)):
            for c in ("XAA", "XCC"): add("ehra", c, s, f"OCU_ISCO08_{a}", 2022, 100 * a * f, "CUR_TYPE_LCU"); add("ehra", c, s, f"OCU_ISCO08_{a}", 2022, 100 * a * f / (10 if c == "XAA" else 4), "CUR_TYPE_USD"); add("ehra", c, s, f"OCU_ISCO08_{a}", 2022, 100 * a * f / (5.5 if c == "XAA" else 2), "CUR_TYPE_PPP")
            for c in ("XBB", "XDD"): add("emta", c, s, f"OCU_ISCO08_{a}", 2021, 5200 * a * f, "CUR_TYPE_LCU")
            for c in ("XBB", "XDD", "XCC"): add("horas1", c, s, f"OCU_ISCO08_{a}", 2021, 40.0)
            add("emp1", "XCC", s, f"OCU_ISCO08_{a}", 2022, 5.0 if s != "T" else 10.0); add("asal1", "XCC", s, f"OCU_ISCO08_{a}", 2022, a * (1.0 if s != "T" else 2.0))
    for s, v in (("T", 90), ("M", 45), ("F", 45)): add("emp1", "XCC", s, "OCU_ISCO08_TOTAL", 2022, v)
    for k in ("horas2", "inf2"): add(k, "XZZ", "T", "OC2_ISCO08_11", 2022, 1.0)
    cob = pd.DataFrame(dict(iso3=["XAA", "XBB", "XCC", "XDD"], ingreso_adi=["high", "low", "low", "low"], emp2_anio=[2022, 2022, np.nan, 2022], d6_strict=[True, True, False, True], d6_anyyear=[True, True, False, True], d6_anyyear_anio=[2022, 2022, np.nan, 2022], d6_res2d=[True, True, False, True],
                            d6_inf=[False, True, False, False], ear_anio=[2022, 2021, np.nan, 2021], ear_origen=["horario", "mensual/horas", None, "mensual/horas"], asal2_anio=[2022, 2022, np.nan, 2022], inf2_anio=[2022, 2022, np.nan, 2022], inflacion_max_desde_anio_ear=[2.0, 60.0, np.nan, np.nan])).set_index("iso3")
    cpi = pd.DataFrame({2021: [90., 80, 100, np.nan, 200], 2022: [100., 100, 100, np.nan, 210], 2023: [105., 160, 100, np.nan, 220], 2024: [110., np.nan, 120, np.nan, 231]}, index=["XAA", "XBB", "XCC", "XDD", "USA"]); fx = pd.DataFrame({y: [10., 50, 4, 1, 1] for y in range(2021, 2025)}, index=cpi.index); fx.loc["XBB", 2024] = np.nan
    return {k: pd.DataFrame(v, columns=["ref_area", "sex", "classif1", "classif2", "time", "obs_value"]) for k, v in F.items()}, fx, fx / 2, cpi, cob

def t11():
    """04d con ILOSTAT sintético: W0, W2 renormalizado, gran grupo 6, mensual/(horas x 52/12), cadena a T*"""
    ilo, fx, ppa, cpi, cob = ilostat(); P, X = D4.construir(ilo, fx, ppa, cpi, cob, "empleo"); c = lambda i: P[P.iso3 == i].set_index("isco2"); a, b, u = c("XAA"), c("XBB"), c("XCC")
    cerca(a.w1_T, [100 * int(i[0]) * 1.1 / 10 for i in a.index], "T* directo: LCU·IPC(2024)/IPC(2022)/TC(2024)"); ok(not a.f_tstar.any() and a.origen.eq("horario").all() and a.grupo.eq("alto").all(), "XAA")
    z = 5200 / (40 * 52 / 12) * (160 / 80) / 50 * 231 / 220; cerca(b.w1_T, [z * int(i[0]) for i in b.index], "mensual/(horas x 52/12), último año con ambos e IPC de EE. UU."); ok(b.f_tstar.all() and b.f_inflacion50.all() and b.f_h2a.all() and b.f_h3c.all() and b.origen.eq("mensual/horas").all(), "banderas XBB")
    cerca(b.w1_F, b.w1_T * .9, "salario por sexo"); cerca(a.w1ppa_T, 2 * a.w1_T, "PPA"); ok(X["excluidos"] == {"XDD": "sin IPC en ningún año"}, X["excluidos"]); ok(len(u) == 9 and u.conjunto.eq("un_digito").all() and u.index[0] == "1_", "país a 1 dígito"); cerca(u.asal_T, 2 * np.arange(1, 10), "asalariados a 1 dígito (PN-5)")
    E = ilo["emp2"].set_index(["ref_area", "sex", "classif1"]).obs_value; N = ilo["inf2"].set_index(["ref_area", "sex", "classif1"]).obs_value; cerca(b.formal["11"], max(E["XBB", "SEX_T", "OC2_ISCO08_11"] - N["XBB", "SEX_T", "OC2_ISCO08_11"], 0), "formal = empleo - informal"); ok(X["estrictos_por_grupo"] == {"alto": 1, "bajo": 1}, "conteos")
    Q = P[P.conjunto == "estricto"].reset_index(drop=True); r = pd.Series(np.exp(np.random.default_rng(1).normal(0, .3, 18)), index=sorted(Q.isco2.unique())); W0, W2, W1g = WE.salarios(Q, "W0", r), WE.salarios(Q, "W2", r), WE.salarios(Q, "W2", r, r1_gg2=True)
    for g in "TMF":
        cerca(W0[g], Q[f"w1_{g}"], "W0 uniforme"); m = lambda W: pd.Series(W * Q[f"asal_{g}"]).groupby([Q.iso3, Q.isco1]).sum() / Q[f"asal_{g}"].groupby([Q.iso3, Q.isco1]).sum(); cerca(m(W2[g]), m(W0[g]), "W2 reproduce el dato de 1 dígito", 1e-9)
    s6, s2 = (Q.isco1 == "6").to_numpy(), (Q.isco1 == "2").to_numpy(); cerca(W2["T"][s6], W0["T"][s6], "gran grupo 6 siempre W0"); ok(not np.allclose(W2["T"][~s6], W0["T"][~s6]), "W2 cambia el resto"); cerca(W1g["T"][s2], W0["T"][s2], "r = 1 en el gran grupo 2"); i = np.flatnonzero((Q.iso3 == "XAA") & (Q.isco1 == "1")); cerca(W2["T"][i[0]] / W2["T"][i[1]], r["11"] / r["12"], "razón r")
    rechaza(lambda: D4.construir(ilo, fx, ppa, cpi, cob, None), "PN-3"); d = dict(ilo); d["ehra"] = pd.concat([ilo["ehra"]] * 2); rechaza(lambda: D4.construir(d, fx, ppa, cpi, cob, "propio"), "más de un valor"); q = cob.copy(); q.loc["XAA", "ear_anio"] = 2020; rechaza(lambda: D4.construir(ilo, fx, ppa, cpi, q, "propio"), "distinto de coverage_matrix")

PRECIOS = pd.DataFrame([dict(api_id=c, modalidad=m, tramo=t, entrada=e * f, salida=5 * e * f, cache_lectura=.1 * e, cache_escritura_corta=1.25 * e, cache_escritura_larga=2 * e) for c, t, e in ((WI.CONFIGS[0], "prompt<=100k", 1.), (WI.CONFIGS[0], "prompt>100k", 5.), (WI.CONFIGS[1], "base", 10.)) for m, f in (("standard", 1), ("batch", .5))])
def arbol(d, tocar=None):
    """2 tareas x 2 generadores x 2 configuraciones; 1 MTok de entrada y 1 de escritura larga por ejecución: Haiku 1 + 2 = 3, Sonnet 30."""
    A = {}
    for t in (1, 2):
        for g in WI.GENERADORES:
            b = f"{t}/{g}"; A[f"{b}/instance.json"] = {"instance": {"checklist": [{"check": "a", "essential": True}, {"check": "b", "essential": False}]}, "excluida": False, "intentos": 1}
            for w, m in (("openai", 30), ("gemma", 120)): A[f"{b}/hinst_{w}.json"] = {"minutes": m}
            for c in WI.CONFIGS:
                u = {c: {"inputTokens": 1e6, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 1e6, "cacheCreationEphemeral5mInputTokens": 0, "cacheCreationEphemeral1hInputTokens": 1e6}}; p = 1 if c == WI.CONFIGS[0] else 10
                A[f"{b}/run_{c}_r1.json"] = {"timeout": False, "deliverable_written": True, "info": {"modelUsage": u, "total_cost_usd_lista": 3.0 * p, "num_turns": 4, "uso_por_turno": {"resumen": {"n_turnos": 25, "prompt_max": 9e4, "prompt_medio": 8e4, "cuadra_prompt": True}}}}; A[f"{b}/judge_{c}_r1.json"] = {"verdict": {"checks": [True, False], "accept": True}, "success_v0": True}
    if tocar: tocar(A)
    for k, v in A.items(): os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True); json.dump(v, open(f"{d}/{k}", "w"))
    return d
def nueva(): return tempfile.mkdtemp(dir=TMP)

def t12():
    """04c (base 1/k, imputación, igualdad con la fórmula de 02c) y 04e (fallos, costo imputado, una sola h_inst)"""
    g = np.random.default_rng(2); soc19 = ["11-1011.00", "11-1021.00", "13-2011.00", "15-1299.04", "19-1011.00"]; ts = pd.DataFrame([(s, 10 * i + j) for i, s in enumerate(soc19) for j in range(4)], columns=["O*NET-SOC Code", "Task ID"]); tr = []
    for s, t in ts.iloc[:-1].itertuples(index=False): tr += [(s, t, "IM", "n/a", g.uniform(1, 5))] + [(s, t, "FT", str(k), g.uniform(0, 30)) for k in range(1, 8)]
    tr = pd.DataFrame(tr, columns=["O*NET-SOC Code", "Task ID", "Scale ID", "Category", "Data Value"]); w = pd.DataFrame({"onet19": ["11-1011.00", "11-1011.00", "11-1021.00", "13-2011.00", "19-1011.00"], "soc10": [111011, 111021, 111021, 132011, 191017]})   # 191017 se rescata con 191019
    base = pd.DataFrame([(111011, "1111"), (111011, "1120"), (111021, "1120"), (132011, "2411"), (151199, "2511"), (151199, "2512"), (191019, "2131"), (999999, "1112"), (999999, "2519"), (999999, "0110")], columns=["soc10", "isco08"]); t, p = C4.pesos_tarea(ts, tr), C4.puente(w, base); L = C4.enlaces(t, p, base.isco08.unique())
    b = base.assign(peso_map=1 / base.groupby("soc10").isco08.transform("nunique")); v = pd.DataFrame({"onet19": [*w.onet19, "15-1299.04"], "soc10": [111011, 111021, 111021, 132011, 191019, 151199]}).merge(b, on="soc10"); v["peso_map"] /= v.groupby("onet19").soc10.transform("nunique"); m = t.merge(v, left_on="onet_soc", right_on="onet19"); m["peso"] = m.pt * m.peso_map
    ref = m.groupby(["isco08", "task_id"], as_index=False).peso.sum(); ref["peso"] /= ref.groupby("isco08").peso.transform("sum"); ref["imputado"] = False; ex = []
    for h, don in (("1112", ["1111"]), ("2519", ["2511", "2512"])): z = ref[ref.isco08.isin(don)].groupby("task_id", as_index=False).peso.sum(); z["peso"] /= z.peso.sum(); ex.append(z.assign(isco08=h, imputado=True))
    q = C4.diferencia(L, pd.concat([ref, *ex])); ok(q["max_dif"] < 1e-12 and q["pares_en_un_solo_lado"] == 0 and q["imputados_iguales"], f"reproduce la fórmula de 02c: {q}"); ok("0110" not in set(L.isco08) and len(L) > len(C4.colapsar(L)), "sin ocupaciones militares y sin colapsar enlaces"); cerca(L.groupby("isco08").w_ot.sum(), 1, "pesos suman 1")
    ok(L[L.soc == "151199"].k_enlaces.eq(2).all() and C4.diferencia(L.assign(w_ot=L.w_ot * 1.1), ref)["max_dif"] > .01, "k y detección de diferencias"); td = pd.DataFrame({"Task ID": [1, 1, 1, 2, 2], "DWA ID": ["a", "b", "c", "a", "c"]}); dr = pd.DataFrame({"DWA ID": ["a", "b", "c"], "Element ID": ["4.A.2.x", "4.A.2.y", "4.A.1.z"]}); ok(list(C4.tipo_actividad([1, 2, 3], td, dr)) == ["procesos_mentales", "informacion_entrada", "sin_dwa"], "tipo de actividad: moda y empate")
    M = pd.DataFrame({"task_id": [1, 2, 3], "clase": ["L3_T1"] * 3, "en_300": [True, True, False]}); G0, G1 = WI.GENERADORES; H, So = WI.CONFIGS; T, pe, Q = E4.aplanar(arbol(nueva()), M, PRECIOS); ok(len(T) == 8 and not pe and Q["max_dif_relativa_con_el_costo_del_cli"] < 1e-12, "árbol completo"); x = T[T.config == H]; cerca(x[["costo_bruto_1h", "costo_bruto_5m", "costo_bruto_sin"]], [[3, 2.25, 2]] * 4, "costos por caché"); ok(T.costo_neto_1h.isna().all(), "neto sin medir")
    T, _, _ = E4.aplanar(arbol(nueva()), M, PRECIOS, {H: {"input": 5e5}, So: {"input": 9e6}}); cerca(T[T.config == H].costo_neto_1h, 2.5, "neto"); cerca(T[T.config == So].costo_neto_1h, 0, "neto truncado en 0")
    def tocar(A):
        A[f"1/{G0}/run_{H}_r1.json"] = {"timeout": True, "deliverable_written": True, "info": {"modelUsage": None}}; A[f"1/{G0}/judge_{H}_r1.json"] = {"verdict": None, "success_v0": False}; A[f"1/{G0}/run_{So}_r1.json"]["deliverable_written"] = False; A[f"1/{G0}/judge_{So}_r1.json"] = {"verdict": None, "success_v0": False}
        A[f"2/{G0}/run_{H}_r1.json"]["info"]["modelUsage"][H]["inputTokens"] = 7e6; del A[f"2/{G0}/hinst_gemma.json"]; A[f"2/{G1}/instance.json"] = {"instance": None, "excluida": True, "intentos": 3}
    T, pe, Q = E4.aplanar(arbol(nueva(), tocar), M, PRECIOS); z = T.set_index(["task_id", "generador", "config"]).loc; ok(not pe and z[1, G0, H].costo_imputado and z[1, G0, H].costo_bruto_1h == 9 and z[1, G0, H].agoto_30min, "costo faltante = máximo de clase y configuración"); ok(not z[1, G0, H].accept and z[1, G0, So].entrega_ausente and z[1, G0, So].costo_bruto_1h == 30 and Q["costo_imputado"] == 1, "agotada y ausente = fallo")
    ok(Q["hinst_con_una_sola_estimacion"] == 1 and Q["excluidas"] == 2, "una sola estimación y excluida"); E = WE.preparar_ejecuciones(T); ok(len(E) == 6 and E.h_inst.tolist() == [1, 1, 1, 1, .5, .5] and E.exito.sum() == 4, f"h_inst con la estimación disponible: {E}"); ok(WE.preparar_ejecuciones(T, "accept").exito.sum() == 4, "el fallo por entrega ausente no depende del criterio")
    for f, n in ((f"1/{G0}/run_{H}_r1.json", "ejecución"), (f"1/{G0}/judge_{H}_r1.json", "juez"), (f"1/{G0}/instance.json", "instancia")): ok(E4.aplanar(arbol(nueva(), lambda A, f=f: A.pop(f)), M, PRECIOS)[1][0][3] == n, "pendiente de infraestructura")
    d = arbol(nueva(), lambda A: A.pop(f"1/{G0}/run_{H}_r1.json")); o = nueva(); M.assign(**{WI.MARCA: True}).to_csv(f"{o}/m.csv", index=False); PRECIOS.to_csv(f"{o}/p.csv", index=False)
    with contextlib.redirect_stderr(io.StringIO()): rc = E4.main(["--raiz", d, "--muestra", f"{o}/m.csv", "--precios", f"{o}/p.csv", "--out-dir", f"{o}/s"])
    ok(rc == 2 and not os.path.exists(f"{o}/s/agent_runs_PRUEBA.parquet"), "con pendientes no se escribe la tabla")

def guardar(I, d):
    """Escribe un mundo con los nombres estándar, sufijo _PRUEBA y marca."""
    for k, n in (WI.ENTRADAS | WI.OPCIONALES).items():
        if k in I: f = f"{d}/{WI.A4.nombre(n, True)}"; x = I[k].assign(**{WI.MARCA: True}); x.to_parquet(f, index=False) if f.endswith("parquet") else x.to_csv(f, index=False)
    return d
def correr(*a):
    b = io.StringIO()
    with contextlib.redirect_stdout(b), contextlib.redirect_stderr(b):
        try: rc = RUN.main([str(x) for x in a])
        except SystemExit as ex: rc = ex.code
    return rc, b.getvalue()
OF = [x for k in WI.DECISIONES for x in (f"--{k.replace('_', '-')}", DEC[k])]

def t13():
    """guardas: una prueba por rechazo. La rama oficial se prueba por funciones; no se ejecuta wd_run.py --oficial"""
    for p, m in (("data/processed/price_table.csv", "datos reales"), ("outputs/api_raw/x.json", "datos reales"), ("outputs/consensus/x.parquet", "datos reales"), ("DATA/raw/x", "datos reales"), ("/etc/hosts", "fuera del repositorio"), ("docs/prereg.md", "solo se lee bajo")): rechaza(lambda: WI.comprobar_lectura(p, False), m)
    d = nueva(); os.symlink("/etc", f"{d}/fuera"); rechaza(lambda: WI.comprobar_lectura(f"{d}/fuera/hosts", False), "fuera del repositorio"); os.symlink(f"{ROOT}/data", f"{d}/datos"); rechaza(lambda: WI.comprobar_lectura(f"{d}/datos/x", False), "datos reales")
    for p in ("outputs/sdi/x", "outputs/drafts/x", "outputs/prompts_local/x", "outputs/api_raw/x", "data/processed", "docs", "paper/x", "analysis"): rechaza(lambda: WI.comprobar_salida(p, True), "protegida")
    rechaza(lambda: WI.comprobar_salida("outputs/analysis/x", False), "solo se escribe bajo"); rechaza(lambda: WI.comprobar_salida("/tmp/x", False), "fuera del repositorio"); rechaza(lambda: WI.comprobar_salida(d, True), "subcarpeta de outputs/analysis"); rechaza(lambda: WI.comprobar_salida("outputs/analysis", True), "subcarpeta")
    S = WI.Salida(f"{d}/s", False); S.tabla("a.csv", pd.DataFrame({"x": [1]})); ok(WI.MARCA in pd.read_csv(f"{d}/s/a_PRUEBA.csv"), "marca en la salida"); rechaza(lambda: S.tabla("a.csv", pd.DataFrame({"x": [1]})), "no se sobrescribe"); rechaza(lambda: WI.agregar_claims([], False), "claims"); M = pd.DataFrame({"x": [1]})
    rechaza(lambda: WI.comprobar_marca("k", M, "a.csv", False), "sin la marca"); rechaza(lambda: WI.comprobar_marca("k", M.assign(**{WI.MARCA: True}), "a.csv", True), "entrada de prueba"); rechaza(lambda: WI.comprobar_marca("k", M, "a_PRUEBA.csv", True), "entrada de prueba"); rechaza(lambda: WI.comprobar_marca("k", {"modo_prueba": True}, "a.json", True), "entrada de prueba")
    rechaza(lambda: WI.leer_puerta(f"{d}/GATE.json"), "no existe"); h = {"a": "1", "b": "2"}; G = {"prereg": WI.SHA_PREREG, "entradas": h}; WI.comprobar_puerta(G, h, WI.SHA_PREREG)
    for q, x, s in ((G, {"a": "1", "b": "3"}, WI.SHA_PREREG), (G, {"a": "1"}, WI.SHA_PREREG), (G, h | {"c": "1"}, WI.SHA_PREREG), (G, h, "0"), (G | {"prereg": "0"}, h, WI.SHA_PREREG)): rechaza(lambda: WI.comprobar_puerta(q, x, s), "GATE")
    def analiza(*a):
        b = io.StringIO()
        with contextlib.redirect_stderr(b):
            try: return RUN.argumentos(list(a)), ""
            except SystemExit as ex: return ex.code, b.getvalue()
    r, e = analiza("--oficial", "--out-dir", "x"); ok(r == 2 and all(f"--{k.replace('_', '-')} " in e for k in DEC), "oficial sin decisiones: las lista todas")
    for i in range(0, len(OF), 2):
        if OF[i] == "--pa18": continue      # N3: prueba 24
        r, e = analiza("--oficial", "--out-dir", "x", *OF[:i], *OF[i + 2:]); ok(r == 2 and OF[i] in e, f"oficial exige {OF[i]}")
    ok(analiza("--oficial", "--out-dir", "x", *OF)[0][0].B == 1000 and analiza("--oficial", "--out-dir", "x", "--B", "200", *OF)[0] == 2 and analiza("--oficial", "--out-dir", "x", "--entrada", "y", *OF)[0] == 2 and analiza("--oficial", "--modo-prueba", "--out-dir", "x")[0] == 2 and analiza("--out-dir", "x")[0] == 2, "argumentos incompatibles")
    for (k, v) in WI.SIN_IMPLEMENTAR: rechaza(lambda: WI.comprobar_decisiones(con(**{k: v})), "no está implementada")
    rechaza(lambda: WI.comprobar_decisiones(con(pa3=None)), "sin fijar"); rechaza(lambda: WI.comprobar_decisiones(con(pa3="otra")), "desconocida"); tx = "\n".join(f"- **{WI.DECISIONES[k][0]}** {k}={v}" for k, v in DEC.items()); WI.decisiones_fechadas(DEC, tx); rechaza(lambda: WI.decisiones_fechadas(con(pa6="cociente"), tx), "PA-6"); rechaza(lambda: WI.decisiones_fechadas(DEC, "- PA-3 sigue abierta"), "PA-3")
    rechaza(lambda: C4.autorizado("una cita cualquiera que no está en el archivo", WI.leer_texto("docs/decisions.md")), "PA-1"); rechaza(lambda: C4.autorizado("", "PA-1"), "PA-1"); C4.autorizado("se corre 04c con datos reales", "- **PA-1**: se corre 04c con datos reales ahora")
    for p in ("docs/x", "data/raw/x", "outputs/api_raw/x", "/tmp/x"): rechaza(lambda: C4.salida_nueva(p, []), "no permitida")
    I = SY.mundo(1); ok(WI.validar(I, False) == [], "mundo válido"); v = lambda k, f, t, of=False: ok(any(t in e for e in WI.validar(I | {k: f(I[k].copy())}, of)), f"validar debía señalar: {t}")
    def pon(c, i, x): return lambda d: (d.__setitem__(c, d[c].where(d.index != i, x)), d)[1]
    v("consenso", pon("n_calificadores", 0, 2), "n_calificadores"); v("consenso", lambda d: d.drop(columns="share"), "faltan columnas"); v("consenso", pon("share", 3, 55.5), "no es la mediana"); v("ratings", lambda d: d.iloc[1:], "3 calificadores"); v("tareas_meta", pon("tipo_actividad", 0, "sin_dwa"), "tipo de actividad"); v("enlaces", pon("w_ot", 0, 5.0), "no suman 1"); v("enlaces", pon("k_enlaces", 0, 9), "k_enlaces"); v("clases", lambda d: d.iloc[1:], "consenso >= L2")
    v("ejecuciones", lambda d: d.iloc[1:], "4 filas"); v("ejecuciones", pon("costo_bruto_1h", 0, np.nan), "costo faltante"); v("ejecuciones", lambda d: d.assign(pendiente_infra=True), "pendientes de infraestructura"); v("ejecuciones", lambda d: d.assign(hinst_min_openai=np.nan, hinst_min_gemma=np.nan), "h_inst"); v("ejecuciones", lambda d: d.assign(accept=True, entrega_ausente=True), "entrega ausente"); v("panel", pon("w1_T", 0, -1.0), "salario no positivo"); v("panel", lambda d: d.assign(grupo="otro"), "grupo desconocido"); v("panel", lambda d: d.assign(asal_F=d.asal_F.where(d.iso3 != "X01")), "(PN-3): X01"); J = I | {"panel": I["panel"].assign(asal_T=I["panel"].asal_T.where(I["panel"].conjunto != "un_digito"))}; rechaza(lambda: WE.punto(WE.Motor(J), R(WE.S0, paises="con_1d"), DEC), "sin empleo", WE.NoDisponible); v("oews", lambda d: d.iloc[1:], "falta r")
    e = " ".join(WI.validar(I, True)); ok(all(t in e for t in ("18796", "1.200", "partición", "no son 46", "no son 85", "no son 66")), "conteos oficiales"); ok(WI.validar({k: x for k, x in I.items() if k != "panel"}, False) == ["panel: falta la entrada"], "entrada ausente")
    A = pd.DataFrame({"estadistico": "kappa_w_test_retest", "panel": WI.PANEL, "cumple": True, "brecha_ok_7d": True}); ok(WI.validar_acuerdo(A, DEC) == [] and len(WI.validar_acuerdo(A.iloc[:1], DEC)) == 2 and len(WI.validar_acuerdo(A.assign(cumple=[True, False, True]), DEC)) == 1 and WI.validar_acuerdo(A.iloc[:0], con(pa2="correr_y_rehacer")) == [], "PA-2")
    hh = dict(consenso="c", ratings="r", acuerdo="a", muestra="m", clases="k"); m4 = {"salidas_sha256": {"consensus_3raters.parquet": "c", "ratings_long.parquet": "r", "agreement.csv": "a"}}; mb = {"salidas_sha256": {"agent_sample_newconsensus.csv": "m", "agent_task_classes_newconsensus.parquet": "k"}, "entradas_sha256": {"consenso": "c"}, "comprobaciones": {"x": True}}; md = WI.leer_texto("docs/decisions.md")
    ok(WI.validar_manifiestos(m4, mb, hh, decisiones_md=md) == [] and WI.validar_manifiestos(m4, mb, hh | {"ratings": "z"}, decisiones_md=md) and WI.validar_manifiestos(m4, mb | {"comprobaciones": {"x": False}}, hh, decisiones_md=md) and len(WI.validar_manifiestos(m4, mb, hh, decisiones_md="")) == 7, "manifiestos de 04a y 04b")
    d = guardar(I | {"nivel_b": SY.celdas_b()}, nueva()); rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r", "--B", 12, "--factor-replicas", .05, *PN); ok(rc == 0, o); fs = sorted(os.listdir(f"{d}/r")); ok(all("PRUEBA" in f for f in fs) and len(fs) > 30, "todas las salidas con sufijo")
    for f in fs: b = open(f"{d}/r/{f}", "rb").read(); ok(WI.MARCA.encode() in b or (f.endswith(".pdf") and b.startswith(b"%PDF") and b"SYNTHETIC TEST DATA" in b), f"marca en {f}")
    m = json.load(open(f"{d}/r/run_manifest_PRUEBA.json")); ok(all("NO DECIDIDO" in x["estado"] for x in m["decisiones"].values()) and m["salidas_sha256"]["tests_family_PRUEBA.csv"] == WI.sha_archivo(f"{d}/r/tests_family_PRUEBA.csv"), "manifiesto"); rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r", "--B", 12, "--factor-replicas", .05, *PN); ok(rc == 2 and "ya existe" in o, "no sobrescribe")
    rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r2", "--B", 12, "--factor-replicas", .05, *PN); ok(rc == 0 and all(WI.sha_archivo(f"{d}/r/{f}") == WI.sha_archivo(f"{d}/r2/{f}") for f in fs if "manifest" not in f), "corrida reproducible"); ok(correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r3")[0] == 2, "Nivel B exige el factor de réplicas")
    I["consenso"].to_parquet(f"{d}/consensus_3raters_PRUEBA.parquet", index=False); rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r4", "--B", 12, "--factor-replicas", .05, *PN); ok(rc == 2 and "sin la marca" in o and os.listdir(f"{d}/r4") == ["validation_report_PRUEBA.json"], "entrada sin marca: solo el informe")

def t14():
    """cost_model y archivos protegidos intactos (decisions.md y deviations.md los edita autor principal: fuera de la base)"""
    p = subprocess.run([sys.executable, "-I", "analysis/test_cost_model.py"], capture_output=True, text=True); ok(p.returncode == 0, p.stderr[-400:]); print("   ", p.stdout.strip().splitlines()[-1]); H = cargar("hp", f"{PREP}/hash_protegidos.py"); antes = dict(reversed(l.rstrip("\n").split("  ", 1)) for l in open(f"{PREP}/sha_before_10exec.txt")); ahora = dict(H.lista())
    for k in ("docs/decisions.md", "docs/deviations.md"): antes.pop(k, None); ahora.pop(k, None)
    ok(antes == ahora, f"protegidos cambiados: {sorted(k for k in set(antes) | set(ahora) if antes.get(k) != ahora.get(k))}"); ok(ahora["docs/prereg.md"] == WI.SHA_PREREG and not os.path.exists(WI.GATE), "preregistro y puerta"); print("   ", len(ahora), "entradas protegidas iguales")

def t15():
    """escala: 18.796 tareas x 88 países con los conteos oficiales (88/46/85/66)"""
    t = time.perf_counter(); I = SY.mundo(7, oficial=True, sub=4, isco4=9); e = WI.validar(I, True); ok(e == [], e); t1 = time.perf_counter(); m = WE.Motor(I); bt = BT.Bootstrap(m, WE.S0, DEC); bt.correr(2, curva=True); t2 = time.perf_counter(); bt.correr(20, curva=True); t3 = time.perf_counter(); [bt.correr(5, (c,)) for c in BT.CAPAS]; t4 = time.perf_counter(); T = SP.curva_especificaciones(m, DEC); t5 = time.perf_counter(); ok(len(T) == SP.N_FILAS, "filas"); Z = RUN.ic_paises(m, DEC, 5); t6 = time.perf_counter(); ok((Z.estado == "ok").all() and Z.etiqueta.nunique() == 5, "IC de las 5 sensibilidades de países")
    a, b = (t3 - t2) / 20, (t4 - t3) / 5; print(f"    mundo y validación {t1 - t:.1f} s | extracción con 4 capas, W0 + W2 y curva: {a * 1e3:.0f} ms | 4 capas por separado: {b * 1e3:.0f} ms | curva de especificaciones: {t5 - t4:.0f} s | IC de 5 sensibilidades de países: {(t6 - t5) / 5 * 1e3:.0f} ms"); print(f"    proyección a B = 1.000: {(1000 * (a + b + (t6 - t5) / 5) + t5 - t4) / 60:.1f} min")

def t16():
    """H1: un calificador falla el test-retest -> S0 con los otros dos (P04-1); capa 1 con 2"""
    A4 = WI.A4
    for q in WI.PANEL:      # se prueba con los tres por igual: ninguno está marcado
        I = SY.mundo(6, fallido=q); ok(WI.validar(I, False, q) == [], WI.validar(I, False, q)); m = WE.Motor(I, q); s2 = [r for r in WI.PANEL if r != q]; ok(m.s0 == R(WE.S0, panel=f"sin_{q}"), "S0 solo cambia de panel")
        n, sh, mi = m.consenso(m.s0.panel); Z = I["ratings"].pivot(index="task_id", columns="rater"); cerca(n, Z["level"][s2].min(axis=1), "nivel = mínimo"); cerca(sh, Z["share"][s2].mean(axis=1), "share = mediana de 2"); cerca(mi, Z["minutes"][s2].mean(axis=1), "minutos = mediana de 2")
        W = {r: I["ratings"][I["ratings"].rater == r].set_index("task_id") for r in WI.PANEL}; V = A4.panel(W, s2, "min", "mediana"); cerca(V[["nivel", "share", "minutos"]], np.c_[n, sh, mi], "igual que 04a"); cerca(WI.consenso_primario(I, q).set_index("task_id"), np.c_[n, sh, mi], "validación y motor usan el mismo consenso")
        C2 = I["consenso"].merge(V[["nivel", "share", "minutos"]].add_suffix(f"_sin_{q}").reset_index(), on="task_id"); ok(WI.validar(I | {"consenso": C2}, False, q) == [], "columnas de 04a"); C2[f"share_sin_{q}"] += 1; ok(any("no coincide con las columnas" in e for e in WI.validar(I | {"consenso": C2}, False, q)), "columnas de 04a distintas")
        ok(any("--regla-par min" in e for e in WI.validar(I, True, q)), "oficial exige las columnas de 2 de 04a"); ok(any("consenso de 2" in e for e in WI.validar(SY.mundo(6), False, q)), "muestra hecha con el consenso de 3: rechazo")
        # el calificador fallido no influye en S0
        J = I | {"ratings": I["ratings"].assign(level=lambda d: d.level.where(d.rater != q, 0), share=lambda d: d.share.where(d.rater != q, 1.0))}; b1, b2 = (BT.Bootstrap(WE.Motor(x, q), m.s0, DEC) for x in (I, J)); x1, x2 = b1.correr(6)["W0"], b2.correr(6)["W0"]; cerca(x1, x2, "S0 y su bootstrap no leen al calificador fallido"); ok(x1.H1a.std() > 0, "varía entre extracciones")
        T = SP.curva_especificaciones(m, DEC, ("S0", "eje")); p = T[T.eje == "panel"]; ok(T.panel.iat[0] == f"sin_{q}" and len(T) == 1 + len(SP.EJES) and set(p.etiqueta) == set(SP.PANELES) - {f"sin_{q}"} | {"haiku"}, "el panel de 3 pasa a sensibilidad"); cerca(T.H1a.iat[0], WE.punto(m, m.s0, DEC)["est"]["H1a"], "fila S0")
    # sorteo con 2: {i, i} devuelve a i; {i, j} la regla de par
    vis = set()
    for s in range(20):
        i = np.random.default_rng(s).integers(0, 2, 2); n, sh, _ = b1.calificadores(np.random.default_rng(s)); L, S = (b1.X[k][:, i] for k in (0, 1)); cerca(n, L.min(1), "sorteo, nivel"); cerca(sh, S.mean(1), "sorteo, share"); vis.add(len(set(i)))
    ok(vis == {1, 2}, "salen pares y repetidos")
    for o in WI.DECISIONES["pa3"][1]: ok(BT.Bootstrap(m, m.s0, con(pa3=o)).correr(3)["W0"][H6].notna().all().all(), f"pa3={o} con 2")
    rechaza(lambda: BT.Bootstrap(m, R(m.s0, panel="solo_gemma"), DEC), "capa 1", NotImplementedError); ok(WE.Motor(SY.mundo(6)).s0 == WE.S0, "sin fallo, S0 no cambia")
    A = pd.DataFrame({"estadistico": "kappa_w_test_retest", "panel": WI.PANEL, "cumple": True, "brecha_ok_7d": True}); f = lambda c, b=True, **k: WI.validar_acuerdo(A.assign(cumple=c, brecha_ok_7d=b), con(pa2=k.get("pa2", "esperar")), k.get("fa"))
    for j, q in enumerate(WI.PANEL):
        c = [i != j for i in range(3)]; e = f(c); ok(len(e) == 1 and f"--calificador-fallido {q}" in e[0], "fallo sin declarar"); ok(f(c, fa=q) == [] and f(c, fa=q, pa2="correr_y_rehacer") == [] and len(f(c, pa2="correr_y_rehacer")) == 1, "fallo declarado"); ok("no registra" in f(True, fa=q)[0] and len(f(c, fa=WI.PANEL[j - 1])) == 2, "declarado sin fallo en agreement.csv")
        b = [i != j for i in range(3)]; ok("no evaluado" in f([None if i == j else True for i in range(3)], b)[0] and any("no registra" in x for x in f([None if i == j else True for i in range(3)], b, fa=q)), "brecha < 7 días: no hay fallo")
    ok("no hay regla" in f([False, False, True])[0], "dos fallos: sin regla")
    I = SY.mundo(6, fallido="openai"); d = guardar(I, nueva()); rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r", "--B", 6, "--calificador-fallido", "openai", *PN); ok(rc == 0, o); M = json.load(open(f"{d}/r/run_manifest_PRUEBA.json")); ok(M["calificador_fallido"] == "openai" and M["panel_S0"] == ["sonnet", "gemma"], "manifiesto"); ok(correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r2", "--B", 6, *PN)[0] == 2, "la misma entrada sin declararlo se rechaza")
    import inspect; ok(RUN.argumentos(["--modo-prueba", "--out-dir", "x"])[0].calificador_fallido is None and inspect.signature(WE.Motor).parameters["fallido"].default is None, "nadie está marcado por defecto")

def t17():
    """H2 y H14: adi, haiku y costo neto obligatorios; PN-7; tramo de precio de Haiku"""
    I = SY.mundo(3); m = WE.Motor(I); ok({"adi", "haiku", "inf04c", "inf04d", "inf04e"} <= set(WI.ENTRADAS), "entradas obligatorias en oficial"); falta = sorted(set(I["consenso"].task_id) - set(I["haiku"].task_id)); ok(len(falta) == 3, "3 tareas sin Haiku")
    x = {o: WE.punto(m, R(WE.S0, panel="haiku"), con(pn7=o)) for o in WI.DECISIONES["pn7"][1]}; ok("3 (excluir)" in x["excluir"]["nota"], x["excluir"]["nota"]); H = I["haiku"].set_index("task_id"); L = I["enlaces"][~I["enlaces"].imputado]; a = {}
    for o in x:      # D por ISCO-4 a mano
        z = L.assign(d=np.where(L.task_id.map(H.nivel).fillna(0) >= 2, L.task_id.map(H.share).fillna(0) / 100, 0), w=L.w_ot * (~L.task_id.isin(falta) if o == "excluir" else 1)); g = (z.w * z.d).groupby(z.isco08).sum() / z.w.groupby(z.isco08).sum(); a[o] = g
        k = m.consenso("haiku"); v = (~m.sin_dato["haiku"])[m.t].astype(float) if o == "excluir" else None; A = m.matriz(*k, "primaria", DEC, v); Q = I["pesos4"].sort_values("isco08"); W = np.array([np.where(Q.isco2 == c, 1.0, 0) for c in m.occ[:18]]); W /= W.sum(1, keepdims=True); im = I["enlaces"].drop_duplicates(["isco08", "isco_origen"]).groupby("isco08").isco_origen.apply(lambda s: g[list(s)].mean()).reindex(Q.isco08).to_numpy(); cerca(A["w_equal"][:18].sum(1), W @ im, f"D con Haiku, {o}")
    ok((a["excluir"] >= a["nivel_0"] - 1e-12).all() and (a["excluir"] > a["nivel_0"]).any(), "las dos reglas difieren"); rechaza(lambda: WE.punto(WE.Motor({k: v for k, v in I.items() if k != "haiku"}), R(WE.S0, panel="haiku"), DEC), "Haiku", WE.NoDisponible)
    N = WI.normalizar({"haiku": pd.DataFrame({"task_id": [1, 2, 2], "level": [2, np.nan, np.nan], "share_delegable": [50, np.nan, np.nan], "minutes_human": [10, np.nan, np.nan], "error": ["", "x", "x"]})})["haiku"]; ok(len(N) == 1 and set(N) == WI.COLS_SENS, "formato del ADI: las llamadas fallidas se descartan")
    import gzip; d = nueva(); gzip.open(f"{d}/h.jsonl.gz", "wt").write('{"task_id": 7, "level": 2, "share_delegable": 40, "minutes_human": 15, "modelo": "haiku", "ts": "2026-10-21T05:52:53"}\n{"task_id": 8, "error": "x", "modelo": "haiku", "ts": "2026-10-21T05:52:53"}\n'); N = WI.normalizar({"haiku": WI.Lector(True)("haiku", f"{d}/h.jsonl.gz")})["haiku"]; ok(N.to_dict("records") == [{"minutos": 15.0, "nivel": 2.0, "share": 40.0, "task_id": 7}], "lectura de .jsonl.gz (archivo inventado)")
    ok(any("adi: tareas" in e for e in WI.validar(I | {"adi": I["adi"].iloc[1:]}, False)) and any("haiku: valores" in e for e in WI.validar(I | {"haiku": I["haiku"].assign(share=200)}, False)), "validación de adi y haiku"); ok(any("costo neto" in e for e in WI.validar(I | {"ejecuciones": I["ejecuciones"].assign(costo_neto_5m=np.nan)}, True)) and WI.validar(I | {"ejecuciones": I["ejecuciones"].assign(costo_neto_5m=np.nan)}, False) == [], "neto obligatorio en oficial")
    # 04e: main con muestra de prueba y sin marca; tramo de Haiku por prompt medio de las llamadas reales (detalle en scripts/test_04e_tramos.py). t = llamadas; num_turns no cuenta
    M = pd.DataFrame({"task_id": [1, 2], "clase": ["L3_T1"] * 2, "en_300": [True, True]}); H_, So = WI.CONFIGS; o = nueva(); PRECIOS.to_csv(f"{o}/p.csv", index=False); M.assign(**{WI.MARCA: True}).to_csv(f"{o}/m.csv", index=False); M.to_csv(f"{o}/real.csv", index=False); json.dump({c: {"input": 10} for c in WI.CONFIGS}, open(f"{o}/f.json", "w"))
    def tokens(n, t): return lambda A: [A[k]["info"]["modelUsage"][c].update(inputTokens=n, cacheCreationInputTokens=0, cacheCreationEphemeral1hInputTokens=0) or A[k]["info"].update(num_turns=99, uso_por_turno={"resumen": {"n_turnos": t, "prompt_max": n / t, "prompt_medio": n / t, "cuadra_prompt": True}}) for k in A for c in WI.CONFIGS if f"/run_{c}" in k]
    def e4(d, s, mu="m.csv", *x):
        b = io.StringIO()
        with contextlib.redirect_stderr(b), contextlib.redirect_stdout(b): return E4.main(["--raiz", d, "--muestra", f"{o}/{mu}", "--precios", f"{o}/p.csv", "--out-dir", f"{o}/{s}", *x]), b.getvalue()
    r = e4(arbol(nueva(), tokens(200000, 4)), "s1", "m.csv", "--costo-fijo", f"{o}/f.json"); q = json.load(open(f"{o}/s1/agent_runs_report_PRUEBA.json")); ok(r[0] == 0 and q["ejecuciones_tramo_100k_prompt_medio_mayor"] == 0 and (q["tramo_haiku"]["tramo_bajo"], q["tramo_haiku"]["tramo_alto"]) == (4, 0) and q["neto_disponible"], f"medio 50 mil: {r}"); ok(q["salidas_sha256"]["agent_runs_PRUEBA.parquet"] == WI.sha_archivo(f"{o}/s1/agent_runs_PRUEBA.parquet"), "hash de la tabla en el informe")
    r = e4(arbol(nueva(), tokens(900000, 4)), "s2"); q = json.load(open(f"{o}/s2/agent_runs_report_PRUEBA.json")); ok(r[0] == 0 and os.path.exists(f"{o}/s2/agent_runs_PRUEBA.parquet") and q["tramo_haiku"]["tramo_alto"] == 4 and q["ejecuciones_tramo_100k_prompt_medio_mayor"] == 0, "prompt medio > 100 mil en Haiku: tramo alto y se escribe la tabla")
    r = e4(arbol(nueva(), lambda A: [tokens(900000, 4)({k: v for k, v in A.items() if f"/run_{So}" in k}), tokens(1000, 4)({k: v for k, v in A.items() if f"/run_{H_}" in k})]), "s3"); ok(r[0] == 0, "Sonnet no tiene tramos")
    r = e4(arbol(nueva(), tokens(1000, 4)), "s4", "real.csv"); ok(r[0] == 2 and "--costo-fijo" in r[1], "sin marca de prueba, el costo fijo es obligatorio"); json.dump({H_: {}}, open(f"{o}/f2.json", "w")); ok("exactamente" in e4(arbol(nueva(), tokens(1000, 4)), "s5", "m.csv", "--costo-fijo", f"{o}/f2.json")[1], "costo fijo incompleto")

def t18():
    """H3 y H4: PA-1 exacta; la puerta ata el código y los informes de 04c, 04d y 04e"""
    c = "se corre con datos reales tras la revisión"
    for x in ("PA-10", "PA-11", "PA-18"): rechaza(lambda: C4.autorizado(c, f"- **{x}**: {c}"), "PA-1 no está resuelta")
    C4.autorizado(c, f"- **PA-1** (18 dic): {c}"); rechaza(lambda: C4.autorizado(c, f"- **PA-1**\n- {c}"), "PA-1 no está resuelta")
    K = WI.hashes_codigo(); ok({f"analysis/{x}" for x in os.listdir("analysis") if x.startswith("wd_") and x != "wd_synth.py"} | {"analysis/cost_model.py"} <= set(K), "todo wd_* de cálculo está en la puerta"); WI.comprobar_codigo({"codigo": K}, K)
    for G in ({}, {"codigo": {k: v for k, v in K.items() if "wd_run" not in k}}, {"codigo": K | {"analysis/wd_inference.py": "0"}}, {"codigo": K | {"otro.py": "0"}}): rechaza(lambda: WI.comprobar_codigo(G, K), "el código no es el revisado")
    h = dict(enlaces="1", tareas_meta="2", panel="3", ejecuciones="4", precios="5", muestra="6"); s = lambda f: {"sha256_script": K[f"scripts/{f}"]}; md = "- **PN-3** (fecha) pn3=propio"
    J = {"inf04c": s("04c_pairs_links.py") | {"base": DEC["pn1"], "salidas_sha256": {"pairs_links.parquet": "1", "tasks_meta.parquet": "2"}}, "inf04d": s("04d_country_panel.py") | {"argumentos": {"anio_asalariados": "propio"}, "salidas_sha256": {"country_panel.parquet": "3"}},
         "inf04e": s("04e_agent_runs_table.py") | {"salidas_sha256": {"agent_runs.parquet": "4"}, "sha256_precios": "5", "sha256_muestra": "6", "pendientes": 0, "neto_disponible": True, "ejecuciones_tramo_100k_prompt_medio_mayor": 0}}
    v = lambda **k: WI.validar_informes(J | {a: J[a] | b for a, b in k.items()}, h, DEC, K, md); ok(v() == [], v())
    for k, t in (({"inf04e": {"sha256_precios": "x"}}, "price_table"), ({"inf04e": {"sha256_muestra": "x"}}, "esta muestra"), ({"inf04e": {"pendientes": 1}}, "infraestructura"), ({"inf04e": {"neto_disponible": False}}, "G2-8"), ({"inf04e": {"ejecuciones_tramo_100k_prompt_medio_mayor": 2}}, "PENDIENTE"), ({"inf04d": {"argumentos": {"anio_asalariados": "empleo"}}}, "PN-3"), ({"inf04d": {"salidas_sha256": {}}}, "hash de panel"), ({"inf04c": {"base": "IBS"}}, "pn1"), ({"inf04c": {"sha256_script": "x"}}, "otra versión")): e = v(**k); ok(len(e) == 1 and t in e[0], e)
    ok("PN-3" in WI.validar_informes(J, h, DEC, K, "- PN-3 sigue abierta: propio")[0], "PN-3 sin registrar")
    import re; md = WI.leer_texto("docs/decisions.md"); op = {k: v[1] for k, v in WI.DECISIONES.items()} | {"pn3": WI.PN3}; hay = [(k, x) for k in op for x in re.findall(rf"\b{k}=(\w+)", md)]; mal = [(k, x) for k, x in hay if x not in op[k]]; ok(len({k for k, _ in hay}) >= 19 and not mal, f"decisions.md registra valores que el código no admite: {mal}")

def t19():
    """H6 y H7: PN-3 y PN-6 sin valor por defecto, con mensaje; todas sus opciones"""
    ilo, fx, ppa, cpi, cob = ilostat(); rechaza(lambda: D4.construir(ilo, fx, ppa, cpi, cob, None), "falta la decisión PN-3"); rechaza(lambda: D4.comprobar_pn3(None, ""), "la toma autor principal"); rechaza(lambda: D4.comprobar_pn3("propio", "- PN-3 pn3=empleo"), "no está registrada"); D4.comprobar_pn3("propio", "- **PN-3** pn3=propio"); rechaza(lambda: D4.comprobar_pn3("empleo", "- **PN-3** pn3=empleo_cercano"), "no está registrada")
    b = io.StringIO()
    with contextlib.redirect_stderr(b): rc = D4.main(["--out-dir", "x", "--autorizacion-pa1", "cita que no existe en el archivo de decisiones"])
    ok(rc == 2 and "PA-1" in b.getvalue(), "04d sin PA-1 no lee datos")
    d = dict(ilo); a = ilo["asal2"]; d["asal2"] = pd.concat([a[a.ref_area != "XAA"], a[a.ref_area == "XAA"].assign(time=2021)]); cob = cob.copy(); cob.loc["XAA", "asal2_anio"] = 2021; f = lambda dd, r: D4.construir(dd, fx, ppa, cpi, cob, r); x = lambda P: P[P.iso3 == "XAA"]
    P, X = f(d, "empleo"); ok(x(P).asal_T.isna().all() and X["estrictos_sin_asalariados"] == {"XAA": "alto"}, "año del empleo: hueco contado, no imputado")
    for r in ("propio", "empleo_cercano"): P, X = f(d, r); ok(x(P).asal_T.notna().all() and x(P).f_asal_anio.all() and (x(P).anio_asal == 2021).all() and not P[P.iso3 == "XBB"].f_asal_anio.any() and X["asalariados_de_otro_anio"] == {"XAA": [2022, 2021]} and not X["estrictos_sin_asalariados"], f"{r}: bandera")
    d["asal2"] = pd.concat([a[a.ref_area != "XAA"], *(a[a.ref_area == "XAA"].assign(time=t) for t in (2021, 2023))]); ok((x(f(d, "empleo_cercano")[0]).anio_asal == 2023).all(), "empate: el más reciente"); d["asal2"] = pd.concat([a[a.ref_area != "XAA"], a[a.ref_area == "XAA"].assign(time=2018)]); P, X = f(d, "empleo_cercano"); ok(X["estrictos_sin_asalariados"] == {"XAA": "alto"} and x(P).anio_asal.isna().all(), "fuera de ± 2 años: sin dato")
    d = guardar(SY.mundo(1), nueva())
    for falta, ident in (("--pn6", "PN-6"), ("--pn7", "PN-7")): i = PN.index(falta); rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/{ident}", "--B", 4, *PN[:i], *PN[i + 2:]); ok(rc == 2 and ident in o and "autor principal" in o and not os.path.exists(f"{d}/{ident}"), f"sin {ident} no corre ni en prueba: {o}")
    ok(not {"pn6", "pn7"} & set(WI.VALORES_PRUEBA), "sin valor, ni siquiera de prueba")
    F = pais("X01", "bajo", F=.5, M=.5) + pais("X02", "medio_bajo", F=.5, M=.5) + pais("X03", "alto", F=.5, M=.5); I = mundo_dos(F); Q = I["panel"]; sp = R(WE.S0, pesos="horas"); c1 = (Q.iso3 == "X01") & (Q.isco2 == "11"); c2 = (Q.iso3 == "X02") & (Q.isco2 == "11"); I["panel"] = Q.assign(horas_T=Q.horas_T.mask(c1 | c2), horas1_T=Q.horas1_T.where(~c1, 20.0).mask(c2)); m = WE.Motor(I)
    rechaza(lambda: WE.punto(m, sp, con(pn6="todo_o_nada")), "faltan horas", WE.NoDisponible); y = WE.punto(m, sp, con(pn6="respaldo_1_digito")); ok(list(y["PA"].iso) == ["X01", "X03"] and "1 dígito: 1; países sin horas: X02" in y["nota"], y["nota"]); cerca(y["pais"]["D_T"], [(.8 * 20 + .2 * 40) / 60, .5], "horas de respaldo a mano"); rechaza(lambda: WE.horas(I["panel"], "asal_", None), "PN-6 sin fijar")
    J = dict(I); J["panel"] = I["panel"].assign(**{c: I["panel"][c].mask(c2, 0.0) for c in ("asal_T", "asal_M", "asal_F", "inf", "formal")}); ok(len(WE.punto(WE.Motor(J), sp, con(pn6="respaldo_1_digito"))["PA"].iso) == 3, "sin empleo en la celda, la hora faltante no excluye")

def t20():
    """H9: NaN en una extracción o fallo interno -> informe de validación, sin resultados"""
    est = dict.fromkeys([*H6, "M[bajo+medio_bajo]"], .1); X = pd.DataFrame({k: np.linspace(0, .2, 10) for k in est}); X.loc[[1, 4], "H3c"] = np.nan; X.loc[2, "H2a"] = np.nan; rechaza(lambda: INF.familia(est, X, est, X, DEC), "{'H2a': 1, 'H3c': 2}")
    d = guardar(SY.mundo(1), nueva()); f0 = INF.familia; c0 = BT.varianza_por_capa
    def con_nan(e, X, *r): X = X.copy(); X.loc[0, "H3b"] = np.nan; return f0(e, X, *r)
    def roto(*a, **k): raise ZeroDivisionError("plantado")
    try:
        INF.familia = con_nan; rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r", "--B", 4, *PN); v = json.load(open(f"{d}/r/validation_report_PRUEBA.json")); ok(rc == 2 and os.listdir(f"{d}/r") == ["validation_report_PRUEBA.json"] and not v["valido"] and "'H3b': 1" in v["errores"][0], f"rechazo con conteo: {v}")
        INF.familia, BT.varianza_por_capa = f0, roto; rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r2", "--B", 4, *PN); v = json.load(open(f"{d}/r2/validation_report_PRUEBA.json")); ok(rc == 3 and not v["valido"] and "ZeroDivisionError: plantado" in v["errores"][0] and len(os.listdir(f"{d}/r2")) == 1, f"fallo interno con informe: {v}")
    finally: INF.familia, BT.varianza_por_capa = f0, c0

def t21():
    """H10-H12 y claims: mediana de κ*_c, D cubierta, IC de las sensibilidades de países, una entrada por número"""
    cerca(WE.mediana_kappa(np.array([1., 2, 4])), 2, "mediana"); cerca(WE.mediana_kappa(np.array([1., 2, 4]), [0, 1, 1]), 3, "con multiplicidad"); ok(np.isnan(WE.mediana_kappa(np.array([np.nan, np.nan, 4]))), "mayoría bajo la rejilla"); cerca(WE.mediana_kappa(np.array([np.nan, 2, 4])), 2, "un país bajo la rejilla cuenta como el menor")
    I = SY.mundo(4); I["panel"] = I["panel"].assign(w1_T=I["panel"].w1_T.mask((I["panel"].iso3 == "X01") & (I["panel"].isco1 == "3"))); T, F, P = RUN.calcular(I, DEC, 10); c = T["R_E_M_by_country.csv"]; i = c.iso3 == "X01"; cerca(c.V_T / c.Dcub_T, c.R_T, "R = V / D cubierta"); ok((abs(c.Dcub_T - c.D_T)[i] > 1e-6).all() and (c.cob_T[i] < 1).all(), "difiere de D si falta ingreso"); cerca(c.Dcub_T[~i], c.D_T[~i], "sin huecos es D")
    g = T["R_E_M_by_group.csv"]; ok(set(g.medida) == {"D", "Dcub", "V", "R", "E", "M", "Rg_sobre_Eg"}, "medidas por grupo"); K = T["kappa_star.csv"]; k = lambda n, u: K[(K.salario == "W0") & (K.q == .5) & (K.nivel == n) & K.unidad.isin(u)].kappa_estrella; gr = P["W0"]["PA"]; z = k("pais", gr.iso[np.isin(gr.grupo, WE.BAJOS)]).to_numpy(); cerca(k("grupo_mediana", ["bajo+medio_bajo"]), [WE.mediana_kappa(z)], "mediana de κ*_c"); ok(K.definicion.notna().all() and "no es kappa*_c" in K[K.nivel == "grupo"].definicion.iat[0] and (K[K.nivel == "grupo_mediana"].ic_lo.dropna() > 0).all(), "rótulos")
    Z = T["robustness_paises_ic.csv"]; ok(Z.etiqueta.nunique() == 5 and (Z.estado == "ok").all() and (Z.ic_lo <= Z.ic_hi)[Z.ic_lo.notna()].all(), "IC por sensibilidad"); e = T["spec_curve.csv"].set_index("etiqueta"); q = Z.set_index(["etiqueta", "estimando"]).estimacion; cerca([q["solo origen horario", h] for h in H6], [e.loc["solo origen horario", h] for h in H6], "misma estimación que la curva de especificaciones")
    X = BT.Bootstrap(WE.Motor(I), R(WE.S0, paises="solo_horario"), DEC, reglas=("W0",)).correr(10)["W0"]; cerca([Z.set_index(["etiqueta", "estimando"]).ic_lo["solo origen horario", "H1a"]], [INF.ic95(X.H1a)[0]], "IC del bootstrap anidado")
    L = RUN.claims(T, {"tests_family.csv": "s"}, {"a": "1"}); D = {x["id"]: x for x in L}; ok(len(D) == len(L), "ids únicos"); n = 0
    for f, t in T.items():
        if f in RUN.GRANDES: ok(D[f"wd.{os.path.splitext(f)[0]}.filas"]["valor"] == len(t), f"entrada de archivo {f}"); continue
        num = [x for x in t.select_dtypes("number").columns if x not in RUN.CLAIMS[f]]; n += len(num) * len(t); ok(all(".".join([f"wd.{os.path.splitext(f)[0]}", *(str(r[y]) for y in RUN.CLAIMS[f]), x]) in D for r in t.to_dict("records") for x in num), f"cada número de {f}")
    ok(n > 1000 and D["wd.tests_family.H1a.veredicto"]["sha256_salida"] == "s", f"{n} números"); rechaza(lambda: RUN.claims({"nueva.csv": pd.DataFrame({"x": [1]})}, {}, {}), "sin regla"); json.dumps(WI.limpio(L)); s = T["spec_summary.csv"].set_index("estimando"); ok((s.minimo <= s.S0).all() and (s.S0 <= s.maximo).all(), "resumen de especificaciones")

def t22():
    """H13 y H15: condiciones y réplicas del Nivel B; veto fijo de lectura en oficial"""
    occ = np.array(["11", "12", "41", "91"], dtype=object); C = SY.celdas_b(1); S = C[[c for c in C if not c.startswith("empleo_rep_")]]; ok(any("sin réplicas" in e for e in LB.validar_celdas(S, occ)), "sin réplicas se rechaza"); A = np.zeros((4, WE.NK + 1)); A[np.arange(4), [0, 1, 4, 12]] = (.8, .6, .4, .2); rechaza(lambda: LB.con_ic(S, A, occ, np.full(WE.NK, 2.), DEC, .05), "sin réplicas")
    v = lambda t: WI.validar_nivel_b(C, t); ok(len(v("")) == 1 and v("- nivel_b=X01 condiciones=1,2,3,4 (fuente)") == [] and v("- nivel_b=X01 condiciones=1,2,3") and v("- nivel_b=X012 condiciones=1,2,3,4") and v("- nivel_b=X01\n- condiciones=1,2,3,4"), "condiciones (1)-(4) por país")
    g = np.random.default_rng(0); n = 1200; M = pd.DataFrame({"pais": "X01", "trimestre": "T1", "isco2": g.choice(occ, n), "formal": g.random(n) < .5, "sexo": g.choice(["M", "F"], n), "edad": "35-54", "empleo": 1.0, "ingreso_h": g.lognormal(1, .5, n), "estrato": 0, "grupo": np.arange(n)}); Q, f = LB.replicas_de_grupos(M, 400, 1); ok(LB.validar_celdas(Q, occ) == [] and f == 1 / 400, "celdas válidas"); cerca(Q.empleo.sum(), n, "total"); r = Q.filter(like="empleo_rep_").to_numpy()
    p = (Q.isco2 == "11").to_numpy(); se = lambda r: np.sqrt(f * ((r[p].sum(0) - Q.empleo[p].sum()) ** 2).sum()); q = Q.empleo[p].sum() / n; ok(abs(se(r) / np.sqrt(n * q * (1 - q)) - 1) < .12, "error estándar analítico con grupos de 1"); cerca(r.sum(0), n, "cada réplica conserva el total del estrato")
    h = LB.replicas_de_grupos(pd.concat([M] * 4), 400, 1)[0].filter(like="empleo_rep_").to_numpy() / 4; ok(abs(se(h) / se(r) - 1) < .12, "4 personas idénticas por hogar no reducen el error"); T = LB.con_ic(Q, A, occ, np.full(WE.NK, 2.), DEC, f); ok((T.ee > 0).any() and T.ic_lo.notna().all(), "IC con réplicas de hogares"); rechaza(lambda: LB.replicas_de_grupos(M.assign(estrato=M.grupo), 5, 1), "un solo grupo")
    # veto: rutas ficticias bajo la carpeta temporal; no se toca la carpeta real
    d = nueva(); z = f"{d}/beamery-study/data/beamery"; os.makedirs(z); open(f"{z}/x.csv", "w").close(); os.symlink(z, f"{d}/enlace"); os.makedirs(f"{d}/beamery-study/data/raw"); open(f"{d}/beamery-study/data/raw/x.csv", "w").close()
    for o in (True, False):
        for x in (f"{z}/x.csv", f"{d}/enlace/x.csv", f"{d}/BEAMERY-study/Data/Beamery/x.csv", f"{d}/beamery-study/data/raw/../beamery/x.csv"): rechaza(lambda: WI.comprobar_lectura(x, o), "vetada")
    ok(WI.comprobar_lectura(f"{d}/beamery-study/data/raw/x.csv", True).endswith("raw/x.csv"), "los directorios públicos siguen permitidos")

def t23():
    """N1 y N2: asalariados a 1 dígito desde EES_TEES_SEX_OCU y cobertura de asalariados por país estricto"""
    ilo, fx, ppa, cpi, cob = ilostat(); f = lambda d, r="empleo_cercano": D4.construir(d, fx, ppa, cpi, cob, r); u = lambda P: P[P.iso3 == "XCC"].set_index("isco2"); a1 = ilo["asal1"]; a2 = ilo["asal2"]
    ok(D4.ARCH["asal1"] == "EES_TEES_SEX_OCU_NB_A" and set(D4.FECHA) == set(D4.ARCH) and {v for k, v in D4.FECHA.items() if k != "asal1"} == {"2026-12-14"}, "una instantánea fechada por serie; las anteriores no cambian")
    ok(f"data/raw/ilostat/{D4.ARCH['asal1']}_{D4.FECHA['asal1']}.csv.gz" in open("data/raw/SHA256_MANIFEST.txt").read(), "la instantánea está en el manifiesto")
    for r in WI.PN3: P, X = f(ilo, r); cerca(u(P).asal_M, np.arange(1, 10), f"hombres, {r}"); cerca(u(P).asal_F, np.arange(1, 10), f"mujeres, {r}"); ok(not u(P).f_asal_anio.any() and X["un_digito"] == {"sin_asalariados": {}, "asalariados_de_otro_anio": {}}, f"mismo año, {r}")
    I = SY.mundo(1); I["panel"] = P; y = WE.punto(WE.Motor(I), R(WE.S0, paises="con_1d"), DEC); ok("XCC" in y["PA"].iso and np.isfinite(y["pais"]["R_T"]).all(), "la sensibilidad con 1 dígito ya se calcula con asalariados")
    P, X = f(ilo | {"asal1": a1.assign(time=2021)}); ok((u(P).anio_asal == 2021).all() and u(P).f_asal_anio.all() and X["un_digito"]["asalariados_de_otro_anio"] == {"XCC": [2022, 2021]} and not X["asalariados_de_otro_anio"], "año propio más cercano, con bandera y aparte de los estrictos")
    P, X = f(ilo | {"asal1": a1.assign(time=2021)}, "empleo"); ok(u(P).asal_T.isna().all() and X["un_digito"]["sin_asalariados"] == {"XCC": "bajo"}, "año del empleo sin dato: hueco contado")
    P, X = f(ilo | {"asal1": a1.assign(time=2021)}, "propio"); ok((u(P).anio_asal == 2021).all(), "último año propio a 1 dígito")
    P, X = f(ilo | {"asal1": a1.iloc[:0].astype({"classif1": object, "sex": object})}); ok(u(P).asal_T.isna().all() and X["un_digito"]["sin_asalariados"] == {"XCC": "bajo"} and not X["estrictos_sin_asalariados"], "sin serie: no se imputa ni bloquea a los estrictos"); I["panel"] = P; rechaza(lambda: WE.punto(WE.Motor(I), R(WE.S0, paises="con_1d"), DEC), "sin empleo", WE.NoDisponible)
    rechaza(lambda: f(ilo | {"asal1": pd.concat([a1, a1])}), "más de un valor")
    # N2
    P0, X = f(ilo); z = X["cobertura_asalariados"]; ok(set(z) == {"XAA", "XBB"} and all(z[c][s]["subgrupos_con_empleo"] == z[c][s]["subgrupos_con_asalariados"] == 18 and z[c][s]["frac_empleo_sin_dato"] == 0 for c in z for s in "TMF"), f"solo estrictos, cobertura completa: {z}")
    q = a2[~((a2.ref_area == "XAA") & a2.classif1.str.endswith(("11", "92")))]; P, X = f(ilo | {"asal2": q}); z = X["cobertura_asalariados"]; e = P[P.iso3 == "XAA"].set_index("isco2")
    for s in "TMF": ok(z["XAA"][s]["subgrupos_con_asalariados"] == 16 and z["XAA"][s]["subgrupos_con_empleo"] == 18 and z["XAA"][s]["subgrupos_sin_dato"] == ["11", "92"], "subgrupos sin dato"); cerca(z["XAA"][s]["frac_empleo_sin_dato"], e[f"emp_{s}"][["11", "92"]].sum() / e[f"emp_{s}"].sum(), "fracción del empleo sin dato")
    ok(z["XAA"]["grupo"] == "alto" and z["XBB"]["T"]["frac_empleo_sin_dato"] == 0 and not X["estrictos_sin_asalariados"], "el conteo no excluye a nadie"); c = [x for x in P if not x.startswith("asal_")]; ok(P[c].equals(P0[c]) and (e.asal_T[["11", "92"]] == 0).all() and P[P.iso3 != "XAA"].equals(P0[P0.iso3 != "XAA"]), "la regla del panel no cambia: el hueco sigue en 0")
    q = a2.assign(obs_value=a2.obs_value.mask((a2.ref_area == "XAA") & a2.classif1.str.endswith("11"), 0.0)); ok(f(ilo | {"asal2": q})[1]["cobertura_asalariados"]["XAA"]["T"]["subgrupos_con_asalariados"] == 18, "un 0 publicado es un dato")
    P, X = f(ilo | {"asal2": a2[a2.ref_area != "XAA"]}); z = X["cobertura_asalariados"]["XAA"]; ok(z["anio_asal"] is None and z["T"]["subgrupos_con_asalariados"] == 0 and z["T"]["frac_empleo_sin_dato"] == 1 and X["estrictos_sin_asalariados"] == {"XAA": "alto"}, "país sin serie: todo el empleo sin dato"); json.dumps(WI.limpio(X))

def t24():
    """N3, N5, N6 y N8: pa18 solo con --nivel-b; 04b y 03b en la puerta; base obligatoria en oews; textos al día"""
    sin = [x for i in range(0, len(OF), 2) if OF[i] != "--pa18" for x in OF[i:i + 2]]; b = io.StringIO()
    a, dec, ru = RUN.argumentos(["--oficial", "--out-dir", "x", *sin]); ok("pa18" not in dec and len(dec) == len(WI.DECISIONES) - 1, "sin --nivel-b no hace falta pa18"); WI.comprobar_decisiones(dec, False); rechaza(lambda: WI.comprobar_decisiones(dec, True), "PA-18"); rechaza(lambda: WI.comprobar_decisiones(dec), "PA-18")
    with contextlib.redirect_stderr(b):
        try: RUN.argumentos(["--oficial", "--out-dir", "x", "--nivel-b", "c.parquet", "--factor-replicas", "1", *sin]); rc = 0
        except SystemExit as ex: rc = ex.code
    ok(rc == 2 and "decisiones sin valor" in b.getvalue() and "--pa18 (PA-18)" in b.getvalue(), "con --nivel-b, pa18 es obligatoria"); ok(RUN.argumentos(["--oficial", "--out-dir", "x", "--nivel-b", "c.parquet", "--factor-replicas", "1", *OF])[1]["pa18"] == DEC["pa18"], "con --nivel-b y pa18")
    rechaza(lambda: WI.cargar({"nivel_b": "c.parquet"}, True, dec), "PA-18"); rechaza(lambda: WI.comprobar_decisiones({k: v for k, v in dec.items() if k != "pa3"}, False), "PA-3")
    tx = "\n".join(f"- **{WI.DECISIONES[k][0]}** {k}={v}" for k, v in dec.items()); WI.decisiones_fechadas(dec, tx); rechaza(lambda: WI.decisiones_fechadas(dec | {"pa18": DEC["pa18"]}, tx), "PA-18")
    md = WI.leer_texto("docs/decisions.md"); ok(WI.registrada("N3", "n3", "pa18_solo_con_nivel_b", md), "N3 consta en decisions.md")
    d = guardar(SY.mundo(1), nueva()); g = RUN.argumentos
    def sin18(argv): x, de, r = g(argv); de.pop("pa18"); return x, de, r
    try: RUN.argumentos = sin18; rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r", "--B", 4, *PN)
    finally: RUN.argumentos = g
    m = json.load(open(f"{d}/r/run_manifest_PRUEBA.json")); ok(rc == 0 and m["decisiones"]["pa18"]["valor"] is None and "no exigida" in m["decisiones"]["pa18"]["estado"], f"corrida completa sin pa18, anotada en el manifiesto: {o[-300:]}")
    # N5
    K = WI.hashes_codigo(); s4, s3 = "scripts/04b_agent_sample_new_consensus.py", "scripts/03b_agent_sample.py"; ok({s3, s4} <= set(K) and len(K) == 15, "04b y 03b en CODIGO"); rechaza(lambda: WI.comprobar_codigo({"codigo": K | {s4: "0"}}, K), s4)
    h = dict(consenso="c", ratings="r", acuerdo="a", muestra="m", clases="k"); ma = {"salidas_sha256": {"consensus_3raters.parquet": "c", "ratings_long.parquet": "r", "agreement.csv": "a"}}; en = {"consenso": "c", "script_04b": K[s4], "script_03b": K[s3]}
    v = lambda e: WI.validar_manifiestos(ma, {"salidas_sha256": {"agent_sample_newconsensus.csv": "m", "agent_task_classes_newconsensus.parquet": "k"}, "entradas_sha256": e, "comprobaciones": {"x": True}}, h, decisiones_md=md, codigo=K); ok(v(en) == [], v(en))
    for k, f in (("script_04b", s4), ("script_03b", s3)): ok(len(v(en | {k: "0"})) == 1 and f in v(en | {k: "0"})[0] and len(v({a: b for a, b in en.items() if a != k})) == 1, f"muestra hecha con otro {f}")
    # N6
    O = pd.DataFrame({"isco2": ["11", "11"], "isco1": "1", "r": [1., 2.], "base": ["BLS", "IBS"]}); L = pd.DataFrame({"base": ["BLS"]}); q = WI.filtrar_base({"oews": O, "enlaces": L}, "BLS", True); ok(q["oews"].r.tolist() == [1.0], "filtra por pn1")
    rechaza(lambda: WI.filtrar_base({"oews": O.drop(columns="base"), "enlaces": L}, "BLS", True), "oews: falta la columna base"); rechaza(lambda: WI.filtrar_base({"oews": O, "enlaces": L.drop(columns="base")}, "BLS", True), "enlaces: falta la columna base"); rechaza(lambda: WI.filtrar_base({"oews": O[O.base == "IBS"], "enlaces": L}, "BLS", True), "sin filas con base=BLS"); rechaza(lambda: WI.filtrar_base({"oews": O, "enlaces": L.assign(base="IBS")}, "BLS", True), "distinta de pn1")
    ok(len(WI.filtrar_base({"oews": O.drop(columns="base"), "enlaces": L.drop(columns="base")}, "BLS", False)["oews"]) == 2, "en prueba la columna sigue siendo optativa")
    # N8
    for f in ("scripts/04c_pairs_links.py", "scripts/04d_country_panel.py", "analysis/wd_inputs.py"): t = open(f).read(); ok(not any(x in t for x in ("PA-1 sigue pendiente", "PA-1 está pendiente", "Uso (tras resolver PA-1)", "NO están tomadas")), f"texto viejo en {f}")
    ok("PENDIENTE" not in RUN.construir_parser().format_help(), "ayuda del parser")

def t25():
    """N4: panel de robustez de la figura H4 (PN-4), cociente R_g / E_g (PA-6) y nota de H2a (H5)"""
    occ = np.array(["11", "12", "41", "91"], dtype=object); A = np.zeros((4, WE.NK + 1)); A[np.arange(4), [0, 1, 4, 12]] = (.8, .6, .4, .2)      # mediana simple 0,5: altas 11 y 12
    C = SY.celdas_b(1).assign(empleo=lambda d: np.where(d.isco2 == "91", 100.0, 1.0)); a = lambda h: h[h.delegabilidad == "alta"].empleo.sum(); e, s = (LB.figura_h4(C, A, occ, con(pn4=x)) for x in ("mediana_empleo", "mediana_simple")); n = (C.edad != "30-34").sum() / 4
    cerca([a(s), a(e)], [2 * n, 3 * n], "el corte ponderado (0,2) pasa el 41 a delegabilidad alta"); ok(s.corte.eq("mediana_simple").all() and e.corte.eq("mediana_empleo").all() and LB.corte_alterno("mediana_simple") == "mediana_empleo" and LB.corte_alterno("mediana_empleo") == "mediana_simple", "el corte queda rotulado")
    I = SY.mundo(1, exito=lambda k, c, j: azar(k, 1) % 3 > 0) | {"nivel_b": SY.celdas_b(1)}; T, F, P = RUN.calcular(I, DEC, 12, .05); k = "level_b_h4_X01"; ok({f"{k}.csv", f"{k}_robustez_mediana_empleo.csv"} <= set(T) and {"fig_h4_X01.pdf", "fig_h4_X01_robustez_mediana_empleo.pdf"} <= set(F), "tabla y figura de robustez")
    ok(T[f"{k}.csv"].corte.eq("mediana_simple").all() and T[f"{k}_robustez_mediana_empleo.csv"].corte.eq("mediana_empleo").all() and all("weighted-median" in p["titulo"] for p in F["fig_h4_X01_robustez_mediana_empleo.pdf"]) and [p["titulo"] for p in F["fig_h4_X01.pdf"]] == ["Formal", "Informal"], "principal: mediana simple; robustez: ponderada"); ok(len(RUN.claims(T, {}, {})) > 0, "claims admite la tabla nueva")
    import wd_fig as FG; ok(all(len(p["titulo"]) * 4.5 < 468 / 2 - 54 for p in F["fig_h4_X01_robustez_mediana_empleo.pdf"]) and FG.figura(F["fig_h4_X01_robustez_mediana_empleo.pdf"]).startswith(b"%PDF"), "el título cabe en su panel")
    g = T["R_E_M_by_group.csv"].set_index(["salario", "grupo", "medida"]); X = BT.Bootstrap(WE.Motor(I), WE.S0, DEC).correr(12); dif = []
    for r in ("W0", "W2"):
        for q in WE.GR: z = g.loc[(r, q, "Rg_sobre_Eg")]; cerca(z.estimacion, g.loc[(r, q, "R")].estimacion / g.loc[(r, q, "E")].estimacion, "R_g / E_g"); cerca([z.ic_lo, z.ic_hi], INF.ic95(X[r][f"R[{q}]"] / X[r][f"E[{q}]"]), "IC por extracción"); ok("informativa" in z.nota and g.loc[(r, q, "M")].nota == "", "rotulada"); cerca(g.loc[(r, q, "M")].estimacion, P[r]["est"][f"M[{q}]"], "M sigue siendo la media de M_c"); dif.append(abs(z.estimacion - g.loc[(r, q, "M")].estimacion))
    ok(max(dif) > 1e-6, "las dos razones difieren"); c = RUN.calcular({k: v for k, v in I.items() if k != "nivel_b"}, con(pa6="cociente"), 4)[0]["R_E_M_by_group.csv"].set_index(["salario", "grupo", "medida"]).estimacion; cerca(c["W0"].unstack()["Rg_sobre_Eg"], c["W0"].unstack()["M"], "con pa6=cociente coincide con M")
    t = T["H2a.csv"]; ok(t.nota.str.contains("replicación").all() and t.nota.str.contains("todos los ocupados").all() and t.nota.str.contains("H5").all() and not T["H3a.csv"].nota.str.contains("ocupados").any(), "nota H5 solo en la tabla de H2a"); m = WE.Motor(I); cerca(WE.punto(m, R(WE.S0, poblacion="ocupados"), DEC)["est"]["H2a"], WE.punto(m, WE.S0, DEC)["est"]["H2a"], "el eje población no mueve H2a, como dice la nota")

def t26():
    """N7 y N9: 04c no escribe en las carpetas de corridas; una carpeta sin run_manifest.json no es una corrida"""
    antes = {p: os.path.exists(p) for p in ("outputs/analysis", "outputs/consensus/zz")}
    for p in ("outputs/analysis", "outputs/analysis/x", "outputs/consensus", "outputs/consensus/zz", "OUTPUTS/Consensus/zz", "data/../outputs/analysis/x", f"{ROOT}/outputs/consensus/zz"): rechaza(lambda: C4.salida_nueva(p, []), "no permitida")
    d = nueva(); os.symlink(f"{ROOT}/outputs/consensus", f"{d}/enlace"); rechaza(lambda: C4.salida_nueva(f"{d}/enlace/zz", []), "no permitida"); ok({p: os.path.exists(p) for p in antes} == antes, "no crea nada"); ok(os.path.isdir(C4.salida_nueva(f"{d}/permitida", [])), "el resto sigue permitido"); ok(D4.C4.VETO_SALIDA == C4.VETO_SALIDA, "04d usa la misma guarda")
    # N9: lectura
    def corrida(M=None, f="a.csv"):
        c = nueva(); open(f"{c}/{f}", "w").write("x\n1\n")
        if M is not None: json.dump({"modo_prueba": True, "salidas_sha256": {f: WI.sha_archivo(f"{c}/{f}")}} | M, open(f"{c}/run_manifest_PRUEBA.json", "w"))
        return c
    L = lambda c, **k: WI.leer_corrida(c, False, **k); rechaza(lambda: L(corrida()), "no es una corrida válida"); ok(L(corrida({}))["modo_prueba"] and L(corrida({}), claves=["a.csv"]), "corrida completa"); rechaza(lambda: L(corrida({}), claves=["b.csv"]), "b.csv"); rechaza(lambda: L(corrida({"salidas_sha256": {"a.csv": "0"}})), "alterada"); rechaza(lambda: L(corrida({"salidas_sha256": {}})), "sin salidas"); rechaza(lambda: L(corrida({"modo_prueba": False})), "otro modo")
    c = corrida({}); os.remove(f"{c}/a.csv"); rechaza(lambda: L(c), "incompleta"); c = corrida({}); open(f"{c}/run_manifest_PRUEBA.json", "w").write("{"); rechaza(lambda: L(c), "ilegible")
    # N9: entradas del oficial (carpetas inventadas; se llama a la función, no al modo oficial)
    def of(quita=None):
        c = nueva(); ru = {}
        for m, ks in WI.CORRIDAS.items():
            os.makedirs(f"{c}/{m[:-5]}"); H = {}
            for k in ks: f = f"{c}/{m[:-5]}/{WI.ENTRADAS[k]}"; open(f, "w").write(k); ru[k] = f; H[WI.ENTRADAS[k]] = WI.sha_archivo(f)
            if m != quita: json.dump({"modo_prueba": False, "salidas_sha256": H}, open(f"{c}/{m[:-5]}/{m}", "w"))
        return ru
    WI.comprobar_corridas(of())
    for m in WI.CORRIDAS: rechaza(lambda: WI.comprobar_corridas(of(m)), "no es una corrida válida")
    r, r2 = of(), of(); rechaza(lambda: WI.comprobar_corridas(r | {"acuerdo": r2["muestra"]}), "no es una corrida válida")
    # N9: fallo al escribir después de un validation_report válido
    d = guardar(SY.mundo(1), nueva()); f0 = RUN.FG.figura
    def roto(*a, **k): raise OSError("disco lleno, plantado")
    try: RUN.FG.figura = roto; rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r", "--B", 4, *PN)
    finally: RUN.FG.figura = f0
    fs = os.listdir(f"{d}/r"); ok(rc == 3 and "ESCRITURA INCOMPLETA" in o and "validation_report_PRUEBA.json" in fs and "run_manifest_PRUEBA.json" not in fs and len(fs) > 1, f"quedan tablas sin manifiesto: {rc}"); rechaza(lambda: L(f"{d}/r"), "no es una corrida válida")
    rc, o = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r2", "--B", 4, *PN); ok(rc == 0 and L(f"{d}/r2")["B"] == 4, "una corrida completa se lee")

def t27():
    """Revisión 08: año de ingreso con IPC, motivos de exclusión exactos, residuo de asalariados por sexo y conteos oficiales"""
    c = lambda P, i: P[P.iso3 == i].set_index("isco2"); f = lambda ilo, fx, ppa, cpi, cob: D4.construir(ilo, fx, ppa, cpi, cob, "empleo")
    ilo, fx, ppa, cpi, cob = ilostat(); P0, X0 = f(ilo, fx, ppa, cpi, cob); ok(not P0.f_ingreso_anio.any() and X0["ingreso_anio_sustituido"] == {}, "con IPC en el año del ingreso nada cambia")
    # como USA: sin IPC en 2022; hay ingreso en 2021 y 2023 (empate: el más reciente)
    d = dict(ilo); h = ilo["ehra"]; a = h[h.ref_area == "XAA"]; d["ehra"] = pd.concat([h, a.assign(time=2021), a.assign(time=2023)]); q = cpi.copy(); q.loc["XAA", 2022] = np.nan; P, X = f(d, fx, ppa, q, cob); a = c(P, "XAA")
    ok((a.anio_ingreso == 2023).all() and a.f_ingreso_anio.all() and not a.f_tstar.any() and (a.anio_empleo == 2022).all() and a.f_h3c.all(), "año sustituido"); cerca(a.w1_T, [100 * int(i[0]) * 110 / 105 / 10 for i in a.index], "deflactado desde el año nuevo"); ok(X["ingreso_anio_sustituido"]["XAA"] == {"conjunto": "estricto", **{s: [(2022, "horario"), (2023, "horario")] for s in "TMF"}} and X["banderas"]["f_ingreso_anio"] == 1, X["ingreso_anio_sustituido"]); ok(not a.f_inflacion50.any(), "inflación 2024: 4,8 %")
    q2 = q.copy(); q2.loc["XAA", 2024] = 170.; ok(c(f(d, fx, ppa, q2, cob)[0], "XAA").f_inflacion50.all(), "inflación recalculada desde el año nuevo"); cerca([D4.inflacion_max(cpi, "XBB", 2021), D4.inflacion_max(cpi, "XBB", 2022), D4.inflacion_max(cpi, "XAA", 2023)], [60, 60, 100 * (110 / 105 - 1)], "fórmula de 02b"); ok(np.isnan(D4.inflacion_max(cpi, "XBB", 2023)), "sin IPC posterior")
    d["ehra"] = pd.concat([h, h[h.ref_area == "XAA"].assign(time=2019), h[h.ref_area == "XAA"].assign(time=2025)]); q3 = q.copy(); q3[2019] = 80.; q3[2025] = 120.; ok(f(d, fx, ppa, q3, cob)[1]["excluidos"]["XAA"] == "sin IPC en el año del ingreso ni en otro año de la ventana", "fuera de ± 2 años no se usa")
    # el mensual con IPC no desplaza a un horario con IPC más lejano
    EH, MM = {("X", "T", 2022): dict.fromkeys("12345678", 1.), ("X", "T", 2020): dict.fromkeys("12345678", 1.)}, {("X", "T", 2022): dict.fromkeys("12345678", 1.)}; z = pd.DataFrame({2020: [1.], 2022: [np.nan]}, index=["X"]); ok(D4.elegir_anio(EH, MM, "X", "T", 2022) == (2022, "horario") and D4.elegir_anio(EH, MM, "X", "T", 2022, z) == (2020, "horario") and D4.elegir_anio(EH, MM, "X", "T", 2022, z * np.nan) is None, "prioridades de 02b")
    # como MMR: IPC solo hasta 2020; mensual/horas
    d = dict(ilo); m, o = ilo["emta"], ilo["horas1"]; d["emta"] = pd.concat([m, m[m.ref_area == "XBB"].assign(time=2020)]); d["horas1"] = pd.concat([o, o[o.ref_area == "XBB"].assign(time=2020)]); q = cpi.copy(); q[2020] = [85., 70., 100., np.nan, 190.]; q.loc["XBB", [2021, 2022, 2023]] = np.nan; q = q[sorted(q)]; y = fx.copy(); y[2020] = [10., 50, 4, 1, 1]; P, X = f(d, y, y / 2, q, cob); b = c(P, "XBB")
    ok((b.anio_ingreso == 2020).all() and b.f_tstar.all() and b.f_ingreso_anio.all() and b.f_h2a.all() and b.f_h3c.all(), "banderas"); cerca(b.w1_T, [5200 * int(i[0]) / (40 * 52 / 12) / 50 * 231 / 190 for i in b.index], "IPC y cambio del último año con ambos, luego IPC de EE. UU.")
    # como PSE y MHL: fuera de todo el panel, también de la PPA
    q = cpi.copy(); q.loc["XDD"] = 100.; y = fx.copy(); y.loc["XDD"] = np.nan; P, X = f(ilo, y, fx / 2, q, cob); ok(X["excluidos"] == {"XDD": "sin tipo de cambio en ningún año"} and "XDD" not in set(P.iso3) and P.w1ppa_T.notna().all(), f"sin tipo de cambio, con PPA: {X['excluidos']}"); ok(f(ilo, y, fx / 2, cpi, cob)[1]["excluidos"]["XDD"] == "sin IPC en ningún año; sin tipo de cambio en ningún año", "los dos motivos")
    q.loc["XDD", [2021, 2022, 2023]] = np.nan; ok(f(ilo, fx, ppa, q, cob)[1]["excluidos"]["XDD"] == "sin IPC en el año del ingreso ni en otro año de la ventana", "IPC solo fuera"); q.loc["XDD"] = [100., np.nan, np.nan, np.nan]; y = fx.copy(); y.loc["XDD", 2021] = np.nan; ok(f(ilo, y, ppa, q, cob)[1]["excluidos"]["XDD"] == "sin ningún año hasta T* con IPC y tipo de cambio a la vez", "nunca a la vez")
    # residuo por sexo y celdas sin dato
    w = ilo["asal2"]; v = w[(w.ref_area == "XAA")]; n = lambda s, k: float(v[(v.sex == f"SEX_{s}") & (v.classif1 == f"OC2_ISCO08_{k}")].obs_value.iloc[0]); S = {s: v[v.sex == f"SEX_{s}"].obs_value.sum() for s in "TMF"}; fila = lambda s, k, x: dict(ref_area="XAA", sex=f"SEX_{s}", classif1=f"OC2_ISCO08_{k}", classif2=None, time=2022, obs_value=x)
    d = dict(ilo); d["asal2"] = pd.concat([w[~((w.ref_area == "XAA") & (w.sex == "SEX_F") & (w.classif1 == "OC2_ISCO08_61"))], pd.DataFrame([fila(s, k, x) for s in "TMF" for k, x in (("TOTAL", S[s] + 5), ("01", 3.), ("X", 2.))])]); P, X = f(d, fx, ppa, cpi, cob); r = X["residuo_asalariados"]["XAA"]; cerca([r["T"], r["M"], r["F"]], [0, 0, n("F", 61) / (S["F"] + 5)], "residuo = TOTAL - subgrupos - FF. AA. - sin clasificar"); a = c(P, "XAA")
    ok(a.asal_falta_F.sum() == 1 and a.asal_falta_F["61"] and a.asal_F["61"] == 0 and not a.asal_falta_M.any() and not a.asal_falta_T.any(), "dato ausente = 0, marcado"); ok(X["residuo_asalariados"]["XBB"] == dict.fromkeys("TMF") and X["residuo_asalariados_resumen"]["F"]["pais_maximo"] == "XAA" and X["residuo_asalariados_resumen"]["F"]["paises"] == 1 and X["residuo_asalariados_resumen"]["F"]["mas_de_1pct"] == 1 and X["residuo_asalariados_resumen"]["T"]["mas_de_1pct"] == 0, X["residuo_asalariados_resumen"]); json.dumps(WI.limpio(X))
    # conteos
    ok((WI.N_PAISES, WI.N_H2A, WI.N_H3C, WI.N_HORARIO) == (88, 46, 85, 66) and [WI.PARTICION[g] for g in WI.GRUPOS[::-1]] == [37, 27, 17, 7] and [WI.PARTICION_H2A[g] for g in WI.GRUPOS[::-1]] == [4, 21, 15, 6], "conteos autorizados"); ok(sum(WI.PARTICION.values()) == 88 and sum(WI.PARTICION_H2A.values()) == 46 and "común de 88" in WI.DECISIONES["pn2"][3] and "(46)" in WI.DECISIONES["pn2"][3] and "(85)" in WI.DECISIONES["pn2"][3], "PN-2")

def t28():
    """Sensibilidad de H3 (PN-3, segunda parte): asalariados por diferencia cuando falta exactamente un sexo"""
    B = dict(iso3="X01", grupo="alto", w1_T=10.0); F = lambda o, T, M, Fe, *s: B | dict(isco2=o, asal_T=T, asal_M=M, asal_F=Fe, **{f"asal_falta_{x}": True for x in s})
    P = SY.panel([F("11", 100., 60., 0., "F"), F("12", 100., 0., 30., "M"), F("21", 100., 120., 0., "F"), F("22", 100., 0., 0., "M", "F"), F("31", 0., 60., 0., "T", "F"), F("32", 100., 60., 0.), F("41", 100., 70., 20.)]); Q, n = WE.completar_por_diferencia(P)
    cerca(Q.asal_F, [40, 30, 0, 0, 0, 0, 20], "mujeres = total - hombres, mínimo 0; un 0 publicado no se toca"); cerca(Q.asal_M, [60, 70, 120, 0, 60, 60, 70], "hombres = total - mujeres"); cerca(Q.asal_T, P.asal_T, "el total no cambia"); ok(n == {"celdas_M": 1, "celdas_F": 2, "paises": ["X01"]}, n); cerca(P.asal_F, [0, 30, 0, 0, 0, 0, 20], "no modifica la entrada")
    # un mundo completo frente al mismo con celdas borradas: la sensibilidad lo recupera; H1 y H2a no cambian
    I = SY.mundo(2); p = I["panel"]; ok((abs(p.asal_T - p.asal_M - p.asal_F) < 1e-9).all(), "identidad en el mundo"); bf, bm = p.iso3.isin(["X01", "X09", "X14"]) & p.isco2.isin(["61", "91"]), p.iso3.eq("X12") & p.isco2.eq("71"); J = dict(I); J["panel"] = p.assign(asal_F=p.asal_F.mask(bf, 0.0), asal_falta_F=bf, asal_M=p.asal_M.mask(bm, 0.0), asal_falta_M=bm); ok(WI.validar(J, False) == [], "panel válido"); m, m0 = WE.Motor(J), WE.Motor(I); P = {}
    for r in ("W0", "W2"):
        x, y, z = WE.punto(m, R(WE.S0, salario=r, asalariados="por_diferencia"), DEC)["est"], WE.punto(m0, R(WE.S0, salario=r), DEC)["est"], WE.punto(m, R(WE.S0, salario=r), DEC); P[r] = z; cerca([x[k] for k in RUN.H3_DIF], [y[k] for k in RUN.H3_DIF], f"{r}: recupera el mundo completo"); ok(all(abs(x[k] - z["est"][k]) > 1e-9 for k in ("H3a", "H3c")), "S0 difiere"); cerca([x[k] for k in ("H1a", "H1b", "H2a", "H1c_pendiente")], [z["est"][k] for k in ("H1a", "H1b", "H2a", "H1c_pendiente")], "los estimandos con el total no cambian")
    T = RUN.h3_por_diferencia(m, DEC, 12, P); ok(len(T) == 2 * len(RUN.H3_DIF) and (T.celdas_completadas_F == 6).all() and (T.celdas_completadas_M == 1).all() and (T.paises_completados == 4).all() and (T.ic_lo <= T.ic_hi).all(), "tabla"); cerca(T.diferencia_con_S0, T.estimacion - T.S0, "diferencia"); X = BT.Bootstrap(m0, WE.S0, DEC).correr(12); cerca(T[(T.salario == "W0") & (T.estimando == "H3c")][["ic_lo", "ic_hi"]], [INF.ic95(X["W0"].H3c)], "mismas extracciones")
    cerca(RUN.h3_por_diferencia(m0, DEC, 3, {r: WE.punto(m0, R(WE.S0, salario=r), DEC) for r in ("W0", "W2")}).diferencia_con_S0, 0, "sin celdas que completar no cambia nada"); ok("asalariados" not in SP.curva_especificaciones(m, DEC, ("S0",)).columns and not any("asalariados" in c for _, _, c in SP.EJES), "fuera de la curva preregistrada"); rechaza(lambda: WE.punto(m, R(WE.S0, asalariados="otra"), DEC), "otra", ValueError)
    v = lambda q, t: ok(any(t in e for e in WI.validar(J | {"panel": q}, False)), t); v(p.assign(asal_falta_F=True), "asal_falta"); v(p.assign(asal_falta_F=0), "asal_falta"); v(p.drop(columns="asal_falta_F"), "faltan columnas")

def t29():
    """Regla de moneda de 04d (21 dic 2026): serie en euros a moneda nacional, también PPA, sexos y series alternativas; sin USD no se toca; tipo desconocido se rechaza"""
    ilo, fx, ppa, cpi, cob = ilostat(); fx.loc["EMU"] = .9; ppa = fx.drop(index="EMU") / 2; f = lambda d, x=fx: D4.construir(d, x, ppa, cpi, cob, "empleo"); W = [c for c in f(ilo)[0] if c.startswith("w1")]; q = lambda P, i: P[P.iso3 == i].reset_index(drop=True); h = ilo["ehra"]
    P0, X0 = f(ilo); m = X0["conversion_moneda"]; ok(m["series_en_euros"] == [] and {(x["iso3"], x["motivo"]) for x in m["series_sin_comprobar"]} == {("XBB", "sin serie CUR_TYPE_USD")} and m["series_revisadas"] == m["series_en_moneda_nacional"] + len(m["series_sin_comprobar"]) == 9, f"sin euros nada cambia; XBB no se puede comprobar: {m}")
    # XAA publicado en euros: LCU = USD x 0,9 en vez de USD x 10
    e = h.assign(obs_value=h.obs_value.where(~((h.ref_area == "XAA") & (h.classif2 == "CUR_TYPE_LCU")), h.obs_value * .9 / 10), source="BB:1"); P, X = f(ilo | {"ehra": e}); cerca(P[W], P0[W], "la conversión recupera el salario en moneda nacional: US$, PPA, los tres sexos y las alternativas", 1e-9); ok(P.drop(columns=W).equals(P0.drop(columns=W)), "solo cambian columnas salariales")
    z = X["conversion_moneda"]["series_en_euros"]; ok([(x["iso3"], x["sexo"], x["anio"], x["origen"], x["uso"], x["fuente"]) for x in z] == [("XAA", s, 2022, "horario", "principal", "BB:1") for s in "TMF"] and X["conversion_moneda"]["paises_en_euros"] == {"principal": ["XAA"], "alternativa": []}, z); cerca([[x["implicito"], x["tipo_nacional"], x["tipo_emu"], x["factor"], x["factor_ppa"]] for x in z], [[.9, 10, .9, 10 / .9, 10 / .9]] * 3, "tipos y factor"); json.dumps(WI.limpio(X))
    # como Bulgaria: WDI publica el factor PPA del país ya en euros; la serie en euros no se convierte para la PPA
    pe = ppa.copy(); pe.loc["XAA"] = 5 * .9 / 10; P, X = D4.construir(ilo | {"ehra": e}, fx, pe, cpi, cob, "empleo"); cerca(P[W], P0[W], "factor PPA en euros: mismo salario en PPA, sin convertir dos veces", 1e-9); ok(X["conversion_moneda"]["ppa_wdi_ya_en_euros"] == ["XAA"] and all(x["factor_ppa"] == 1 and x["factor"] > 1 for x in X["conversion_moneda"]["series_en_euros"]), "registrado"); pe.loc["XAA"] = 2.0; rechaza(lambda: D4.construir(ilo | {"ehra": e}, fx, pe, cpi, cob, "empleo"), "moneda del factor PPA")
    # serie mensual alternativa en euros de un país con ancla horaria en moneda nacional (como HUN y SWE)
    a = h[h.ref_area == "XAA"]; al = a.assign(obs_value=a.obs_value * 100.0 * np.where(a.classif2 == "CUR_TYPE_LCU", .9 / 10, 1)); o = ilo["horas1"]; d = ilo | {"emta": pd.concat([ilo["emta"], al]), "horas1": pd.concat([o, a[a.classif2 == "CUR_TYPE_LCU"].assign(classif2=None, obs_value=40.0)])}; P, X = f(d); b, b0 = q(P, "XAA"), q(P0, "XAA")
    cerca(b.w1_T_mensual, b0.w1_T * 100 / (40 * 52 / 12), "alternativa convertida"); cerca(b[["w1_T", "w1_M", "w1_F", "w1ppa_T", "w1_T_horario"]], b0[["w1_T", "w1_M", "w1_F", "w1ppa_T", "w1_T_horario"]], "la principal no cambia"); ok(X["conversion_moneda"]["paises_en_euros"] == {"principal": [], "alternativa": ["XAA"]} and (b.origen == "horario").all(), "rotulada como alternativa")
    # rechazos y casos límite de la función
    lcu = lambda k: dict.fromkeys("123456789", 1.0 * k); g = lambda i, n, e=.9, n24=None: D4.moneda_serie(lcu(i), lcu(1), lcu(2), "Z", 2022, pd.DataFrame({2022: [n, e], 2024: [n if n24 is None else n24, e]}, index=["Z", "EMU"]), pd.DataFrame({2022: [n / 2]}, index=["Z"]))
    ok(g(10, 10)["estado"] == "nacional" and g(8.1, 10)["estado"] == "nacional" and g(.9, .9)["estado"] == "nacional" and g(.9, 1.)["estado"] == "nacional", "dentro de 20 %: no se toca"); ok(g(.905, 10)["estado"] == "euros" and g(.905, 10)["factor"] == 10 / .9, "euro con tolerancia de 1 %, factor con WDI"); ok(g(np.nan, 10)["factor"] == 1 and "CUR_TYPE_USD" in g(np.nan, 10)["motivo"] and "nacional" in g(.9, np.nan)["motivo"], "sin comprobar: factor 1")
    for i, n, em in ((7., 10., .9), (13., 10., .9), (.92, 10., .9), (.9, 10., np.nan)): rechaza(lambda: g(i, n, em), "no es el nacional")
    rechaza(lambda: g(.9, 10, .9, .9), "entrada en el euro"); rechaza(lambda: f(ilo | {"ehra": e.assign(obs_value=np.where((e.ref_area == "XAA") & (e.classif2 == "CUR_TYPE_LCU"), e.obs_value * 3, e.obs_value))}), "XAA 2022")
    P, X = f(ilo | {"ehra": h.assign(obs_value=h.obs_value / 1000)}); ok(X["conversion_moneda"]["series_en_euros"] == [], "un error de unidad en LCU y USD a la vez (Madagascar) no lo ve ni lo corrige esta regla"); cerca(q(P, "XAA").w1_T, q(P0, "XAA").w1_T / 1000, "se conserva como está publicado")

def t30():
    """Exclusión declarada de Madagascar y sensibilidad x 1.000: misma muestra en todo lo que cuelga de S0"""
    I0 = SY.mundo(4); p = I0["panel"]; c0 = p.iso3 == "X01"; K = [c for c in p if c.startswith(("w1_", "w1ppa_"))]; ok(p[c0].grupo.eq("bajo").all() and p[c0].f_h2a.all() and p[c0].f_h3c.all() and set(WI.EXCLUSIONES) == {"MDG"}, "X01 hace de Madagascar: ingreso bajo, en H2a y H3c")
    J = p.assign(iso3=p.iso3.where(~c0, "MDG"), anio_ingreso=2022); J[K] = J[K].mul(np.where(J.iso3 == "MDG", .001, 1), axis=0); I = I0 | {"panel": J}; ok(WI.validar(I, False) == [], WI.validar(I, False)); sin, ent = I0 | {"panel": p[~c0]}, I0; m, ms, m0 = WE.Motor(I), WE.Motor(sin), WE.Motor(ent); v = lambda e: [e[k] for k in SP.COLS]
    for w in ("W0", "W2"):
        for n, c in [("S0", {}), *SP.PAISES, ("PPA", {"moneda": "ppa"}), ("ocupados", {"poblacion": "ocupados"}), ("diferencia", {"asalariados": "por_diferencia"})]: x, y = (WE.punto(z, R(WE.S0, salario=w, **c), DEC) for z in (m, ms)); cerca(v(x["est"]), v(y["est"]), f"{n}, {w}: excluido = borrado a mano"); ok("MDG" not in x["PA"].iso, n)
        cerca(v(WE.punto(m, R(WE.S0, salario=w, implausibles="x_factor"), DEC)["est"]), v(WE.punto(m0, R(WE.S0, salario=w), DEC)["est"]), f"x 1.000 recupera el mundo sin error de unidad, {w}", 1e-9)
    cerca(v(WE.punto(m, R(WE.S0, moneda="ppa", implausibles="x_factor"), DEC)["est"]), v(WE.punto(m0, R(WE.S0, moneda="ppa"), DEC)["est"]), "x 1.000 también en PPA", 1e-9); y = WE.tratar_implausibles(J, "x_factor"); o = [c for c in J if c not in K]; cerca(y[K], p[K], "todas las columnas salariales, todos los sexos", 1e-9); ok(y[o].equals(J[o]) and J[J.iso3 == "MDG"].w1_T.max() < 1, "nada más cambia y no se modifica la entrada")
    x = WE.punto(m, R(WE.S0, implausibles="publicado"), DEC); cerca(x["pais"]["R_T"][list(x["PA"].iso).index("MDG")], 0, "publicado: salario casi nulo, R = 0"); rechaza(lambda: WE.punto(m, R(WE.S0, implausibles="otra"), DEC), "otra", ValueError)
    # corrida completa: todo igual que con el país borrado, salvo la tabla de Madagascar
    T, F, P = RUN.calcular(I, DEC, 8); T2, F2, _ = RUN.calcular(sin, DEC, 8); ok(set(T) == set(T2) and all(T[k].reset_index(drop=True).equals(T2[k].reset_index(drop=True)) for k in T if k != "robustness_madagascar.csv"), "bootstrap, κ*, curva, capas, regla nula y especificaciones usan la misma muestra"); ok(not any("MDG" in set(T[k][c]) for k in T if k != "robustness_madagascar.csv" for c in ("iso3", "unidad") if c in T[k]), "ninguna otra tabla lo trae"); ok("implausibles" not in T["spec_curve.csv"] and len(T["spec_curve.csv"]) == SP.N_FILAS, "la curva preregistrada no cambia de tamaño")
    Z = T["robustness_madagascar.csv"]; n = p[p.conjunto == "estricto"].drop_duplicates("iso3"); a = lambda i: Z[Z.caso == SP.MADAGASCAR[i][0]]; ok(len(Z) == 3 * 2 * len(SP.COLS) and all(a(i)[["n_paises", "n_bajo", "n_h2a", "n_h3c"]].drop_duplicates().to_numpy().tolist() == [[len(n) - (i == 0), int((n.grupo == "bajo").sum()) - (i == 0), int(n.f_h2a.sum()) - (i == 0), int(n.f_h3c.sum()) - (i == 0)]] for i in range(3)), "conteos por caso"); ok([bool(a(i).madagascar_en_la_muestra.all()) for i in range(3)] == [False, True, True], "quién lo incluye")
    q = lambda i, k, c: float(a(i)[(a(i).salario == "W0") & (a(i).estimando == k)][c].iloc[0]); cerca(q(0, "H1a", "estimacion"), P["W0"]["est"]["H1a"], "caso S0"); cerca(a(0).diferencia_con_S0.dropna(), 0, "S0 sin diferencia"); X = BT.Bootstrap(m0, WE.S0, DEC).correr(8)["W0"]; cerca([q(1, "H1a", "ic_lo"), q(1, "H1a", "ic_hi")], INF.ic95(X.H1a), "IC de x 1.000 = bootstrap del mundo sin error", 1e-9); ok(q(2, "M[bajo]", "estimacion") < q(1, "M[bajo]", "estimacion"), "sin corregir baja M del grupo bajo"); ok("(2 países)" in " ".join(T["H3b.csv"].nota), "la nota de H3b cuenta los países reales del grupo")
    # registro: conteos, año para el que vale la regla y manifiesto
    e = WI.registro_exclusiones(J, True); ok(e["muestra_validada"]["estrictos"] == len(n) and e["muestra_analizada"] == {k: v - (k in ("estrictos", "bajo", "h2a", "h3c", "horario")) for k, v in e["muestra_validada"].items()} and "inferido" in e["paises"]["MDG"]["nota_factor"] and "12:42 PM" in e["paises"]["MDG"]["decision"], e)
    for z in (J.assign(anio_ingreso=2023), J[J.iso3 != "MDG"], J.assign(origen="mensual/horas"), J.drop(columns="anio_ingreso")): rechaza(lambda: WI.registro_exclusiones(z, True), "exclusión de MDG")
    ok(WI.registro_exclusiones(p, False)["paises"]["MDG"]["en_el_panel"] is False, "en prueba no hace falta que esté"); d = guardar(I, nueva()); rc, s = correr("--modo-prueba", "--entrada", d, "--out-dir", f"{d}/r", "--B", 4, *PN); ok(rc == 0, s); M = json.load(open(f"{d}/r/run_manifest_PRUEBA.json"))["exclusiones"]; ok(M == json.loads(json.dumps(WI.registro_exclusiones(J, False))) and json.load(open(f"{d}/r/validation_report_PRUEBA.json"))["exclusiones"] == M and M["paises"]["MDG"]["motivo"], "manifiesto e informe de validación")
    md = WI.leer_texto("docs/decisions.md"); ok("21 dic 2026, 12:42 PM" in md and "Madagascar" in md, "la decisión consta en decisions.md")

C4, D4, E4 = (cargar(n, f"scripts/{f}") for n, f in (("c4", "04c_pairs_links.py"), ("d4", "04d_country_panel.py"), ("e4", "04e_agent_runs_table.py"))); import wd_run as RUN

def main(argv):
    global TMP, n_ok
    P = {int(k[1:]): f for k, f in sorted(globals().items()) if k[0] == "t" and k[1:].isdigit()}; que = [int(x) for x in argv] or sorted(P); TMP = tempfile.mkdtemp(prefix="tmp_test_", dir=PREP); L, mal = [f"Pruebas sintéticas de analysis/wd_* y scripts/04c-04e. {WI.ahora()}. Commit base {WI.commit()}. {WI.VERSIONES}", "Decisiones PA-*/PN-*: VALORES DE PRUEBA, no decididos."], 0
    try:
        for i in que:
            n0, t, b, s = n_ok, time.time(), io.StringIO(), "OK"
            try:
                with contextlib.redirect_stdout(b): P[i]()
            except Exception as ex: s = f"FALLA: {type(ex).__name__}: {ex}"; mal += 1
            L.append(f"{i:>2} {s} | {P[i].__doc__.splitlines()[0]} | {n_ok - n0} comprobaciones | {time.time() - t:.1f} s"); print(L[-1], flush=True)
            if b.getvalue(): L.append(b.getvalue().rstrip()); print(L[-1], flush=True)
    finally: shutil.rmtree(TMP, ignore_errors=True)
    L.append(f"{len(que) - mal}/{len(que)} pruebas correctas; {n_ok} comprobaciones"); print(L[-1])
    if not argv:
        with open(f"{PREP}/test_wd_analysis.log", "w") as fh: fh.write("\n".join(L) + "\n")
    return int(mal > 0)

if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
