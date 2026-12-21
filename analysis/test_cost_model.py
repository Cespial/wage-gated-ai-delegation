"""Pruebas con datos sintéticos (ningún salario ni país real). Uso: .venv/bin/python -I analysis/test_cost_model.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from cost_model import (costo_ejecucion, costo_por_logro, kappa, viable, razon_viabilidad, S_SENSIBILIDAD, h_inst, kappa_clase, elegir_config,
                        kappa_tareas, curva_absoluta, kappa_estrella, REJILLA_D4, exito, capacidad_salario)
n = 0
def ok(c):
    global n; assert c; n += 1

# --- v0 (D2) ---
p = pd.Series({"entrada": 2.0, "salida": 10.0, "cache_lectura": 0.10, "cache_escritura_corta": 2.5, "cache_escritura_larga": 4.0})
u = {"input": 1_000_000, "cache_read": 1_000_000, "cache_write_corta": 1_000_000, "output": 1_000_000}
ok(abs(costo_ejecucion(u, p) - (2 + 0.1 + 2.5 + 10)) < 1e-9)
ok(abs(costo_ejecucion(u, p, cache=False) - (3 * 2 + 10)) < 1e-9)
ok(abs(costo_por_logro([1, 1, 1, 1], [1, 1, 0, 0]) - 2.0) < 1e-12 and costo_por_logro([1], [0]) == float("inf"))
ok(abs(kappa([2.0], [50], [120])[0] - 2.0) < 1e-12)                       # 2 US$ / (0,5 x 2 h)
ok(viable([6.0], [10.0], [2])[0] and not viable([7.5], [10.0], [2])[0])    # L2: s = 0,30 -> umbral 7
ok(viable([8.9], [10.0], [3])[0] and not viable([9.1], [10.0], [3])[0])    # L3: s = 0,10 -> umbral 9
for s in S_SENSIBILIDAD: ok(viable([0.0], [1.0], [2], s)[0])
ok(abs(razon_viabilidad([1, 1], [0.5, 0.5], [1, 0]) - 0.5) < 1e-12)

# --- G2-1: h_inst = media geométrica de dos estimaciones ciegas (minutos -> horas) ---
ok(abs(h_inst([30], [120])[0] - 1.0) < 1e-12)                              # sqrt(30*120) = 60 min
ok(abs(h_inst([0], [90])[0] - 1.5) < 1e-12 and np.isnan(h_inst([0], [0])[0]))

# --- G2-1: kappa_k = sum costo / sum(exito * h_inst) por clase y configuración ---
ej = pd.DataFrame([
    # clase A: Haiku barato con 3/4 éxitos; Sonnet caro con 4/4 -> gana Haiku
    *[dict(clase="A", config="haiku", costo=0.01, exito=e, h_inst=0.5) for e in (1, 1, 1, 0)],
    *[dict(clase="A", config="sonnet", costo=0.10, exito=1, h_inst=0.5) for _ in range(4)],
    # clase B: Haiku 1/4 (< 50 %, aunque más barato por hora lograda) y Sonnet 2/4 (= 50 %, elegible) -> gana Sonnet
    *[dict(clase="B", config="haiku", costo=0.001, exito=e, h_inst=1.0) for e in (1, 0, 0, 0)],
    *[dict(clase="B", config="sonnet", costo=0.20, exito=e, h_inst=1.0) for e in (1, 1, 0, 0)],
    # clase C: sin ningún éxito -> no viable hoy
    *[dict(clase="C", config=c, costo=0.05, exito=0, h_inst=2.0) for c in ("haiku", "sonnet") for _ in range(3)],
])
kc = kappa_clase(ej)
ka = kc.set_index(["clase", "config"]).kappa
ok(abs(ka["A", "haiku"] - 0.04 / 1.5) < 1e-12 and abs(ka["A", "sonnet"] - 0.40 / 2.0) < 1e-12)
ok(np.isinf(ka["C", "haiku"]) and not kc[kc.clase == "C"].elegible.any())
ok(not kc.set_index(["clase", "config"]).elegible["B", "haiku"])             # éxito 25 % < 50 %
el = elegir_config(kc).set_index("clase")
ok(el.config["A"] == "haiku" and el.config["B"] == "sonnet")                 # el más barato no elegible no gana
ok(abs(el.kappa["B"] - 0.80 / 2.0) < 1e-12)
ok(pd.isna(el.config["C"]) and np.isinf(el.kappa["C"]) and not el.viable_hoy["C"])

# --- kappa por tarea y sensibilidades ---
tar = pd.DataFrame({"clase": ["A", "A", "C"], "share": [50, 100, 80], "minutos": [60, 60, 60]})
kA = 0.04 / 1.5
ok(np.allclose(kappa_tareas(tar, el.reset_index())[:2], [kA, kA]) and np.isinf(kappa_tareas(tar, el.reset_index())[2]))
ok(np.allclose(kappa_tareas(tar, el.reset_index(), "por_a")[:2], [kA / 0.5, kA]))
ok(np.allclose(kappa_tareas(tar, el.reset_index(), "x3")[:2], [3 * kA] * 2) and np.allclose(kappa_tareas(tar, el.reset_index(), "x10")[:2], [10 * kA] * 2))
ok(np.allclose(kappa_tareas(tar, el.reset_index(), "v0", c_v0=pd.Series([1.0, 1.0, 1.0]))[:2], [2.0, 1.0]))
# una clase no viable nunca es viable a ningún salario
ok(not viable(kappa_tareas(tar, el.reset_index())[2:], [1e9], [2])[0])

# --- D4: rejilla absoluta ---
ok(abs(REJILLA_D4[0] - 0.01) < 1e-12 and abs(REJILLA_D4[-1] - 100) < 1e-9)
w, d = np.ones(4), np.ones(4); sal = np.array([1.0, 2.0, 10.0, 100.0]); niv = np.full(4, 2)   # umbrales 0,7 1,4 7 70
ca = curva_absoluta(w, d, sal, niv)
ok((np.diff(ca.R.values) <= 1e-12).all())                                    # R no crece con kappa
ok(ca.R.iloc[0] == 1.0 and ca.R.iloc[-1] == 0.0)
ks = kappa_estrella(ca, 0.5)
ok(7.0 > ks >= REJILLA_D4[REJILLA_D4 < 7.0].max() - 1e-12)   # R >= 0,5 mientras kappa < 7 (viables las de salario 10 y 100)
ok(np.isnan(kappa_estrella(curva_absoluta(w, d, np.full(4, 1e-6), niv), 0.5)))

# --- G2b-5: criterio de éxito y sensibilidad sin umbral ---
ok(not exito([True, False], [True, True], True) and exito([True, False], [True, True], True, "accept"))   # falla una esencial con accept
ok(exito([True, False], [True, False], True) and not exito([True, True], [True, True], False, "accept"))  # no esencial falla: éxito; sin accept: fallo
ok(not exito([True, True], [True, True], False))
kc0 = kappa_clase(ej, umbral=None); el0 = elegir_config(kc0).set_index("clase")
ok(el0.config["B"] == "haiku" and abs(el0.kappa["B"] - 0.004 / 1.0) < 1e-12)   # sin umbral gana Haiku (1/4 éxitos, más barato por hora lograda)
ok(el0.config["A"] == "haiku" and pd.isna(el0.config["C"]) and np.isinf(el0.kappa["C"]))   # sin éxitos sigue sin ser viable

# --- G2b-1: R, E, M ---
# 4 tareas de igual peso: 2 en clases con kappa finito (ambas viables), 2 en clases sin configuración elegible -> R = 0,5, E = 0,5, M = 1
cs = capacidad_salario(np.ones(4), np.ones(4), [0.1, 0.2, np.inf, np.inf], [1, 1, 0, 0])
ok(abs(cs["R"] - 0.5) < 1e-12 and abs(cs["E"] - 0.5) < 1e-12 and abs(cs["M"] - 1.0) < 1e-12)
# E = 0: ninguna clase con kappa finito -> R = 0, M no definida
cs0 = capacidad_salario(np.ones(3), np.ones(3), [np.inf] * 3, [0, 0, 0])
ok(cs0["R"] == 0.0 and cs0["E"] == 0.0 and np.isnan(cs0["M"]))
# M < 1 con pesos: finitas con pesos 3 y 1, solo la de peso 1 viable; una infinita de peso 4 -> R = 1/8, E = 4/8, M = 1/4
cs1 = capacidad_salario([3, 1, 4], [1, 1, 1], [1.0, 1.0, np.inf], [0, 1, 0])
ok(abs(cs1["R"] - 0.125) < 1e-12 and abs(cs1["E"] - 0.5) < 1e-12 and abs(cs1["M"] - 0.25) < 1e-12)
# coherencia con la cadena: kappa inf nunca es viable, así que R <= E siempre
kt = kappa_tareas(tar, el.reset_index()); vv = viable(kt, [1e9] * 3, [2] * 3)
c2 = capacidad_salario([1, 1, 1], [0.5, 1, 0.8], kt, vv); ok(c2["R"] <= c2["E"] + 1e-12 and abs(c2["M"] - 1.0) < 1e-12)
print(f"OK: {n} pruebas sintéticas")
