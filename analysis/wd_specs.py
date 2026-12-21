"""Curva de especificaciones y sensibilidades nombradas (prereg §4-§6). Estimaciones puntuales: una fila por especificación (el IC de las sensibilidades
de países sale de wd_run.ic_paises). Con un calificador fallido S0 usa los dos restantes y el panel de 3 pasa al eje. No abre archivos."""
import dataclasses, itertools
import numpy as np, pandas as pd
import wd_estimands as WE, wd_inputs as WI
DT, SS, SAL, KAP = ("primaria", "L2+", "L3", "a_sin_umbral"), (None, .10, .20, .30, .50), ("W0", "W2"), ("G2-1", "v0", "por_a", "x3", "x10")
PANELES = ("panel3", "sin_sonnet", "sin_openai", "sin_gemma", "solo_gemma", "adi")
R = dataclasses.replace
# (eje, etiqueta, cambios respecto de S0). Los que no tienen insumo se reportan 'no disponible'.
EJES = [*[("d_t", x, {"dt": x}) for x in DT[1:]], *[("s", f"uniforme {x:.2f}", {"s": x}) for x in SS[1:]], ("salario", "W2", {"salario": "W2"}), ("moneda", "PPA", {"moneda": "ppa"}),
        ("poblacion", "todos los ocupados", {"poblacion": "ocupados"}), ("pesos", "horas", {"pesos": "horas"}), ("pesos_isco4", "iguales", {"pesos4": "iguales"}), ("pesos_isco4", "OES", {"pesos4": "oes"}),
        *[("panel", x, {"panel": x}) for x in PANELES[1:] + ("haiku",)], *[("kappa", x, {"kappa": x}) for x in KAP[1:]], *[("config", x, {"config": x}) for x in WI.CONFIGS],
        ("precio", "x0.5", {"precio": .5}), ("precio", "x0.1", {"precio": .1}), ("cache", "5 min", {"cache": "5m"}), ("cache", "sin caché", {"cache": "sin"}), ("costo", "neto", {"costo": "neto"}), ("tareas", "ESCO", {"tareas": "esco"}),
        ("paises", "98 (retroceso de año)", {"paises": "98"}), ("paises", "con 1 dígito", {"paises": "con_1d"}), ("paises", "sin GIN, MMR, LBN", {"paises": "sin_tstar"}), ("paises", "sin inflación > 50 %", {"paises": "sin_inflacion"}),
        ("paises", "solo origen horario", {"paises": "solo_horario"}), ("agregacion", "ponderada por empleo", {"agregacion": "empleo"}), ("exito", "accept solo", {"exito": "accept"}), ("exito", "sin umbral", {"exito": "sin_umbral"}),
        *[("generador", x, {"generador": x}) for x in WI.GENERADORES], ("r_gran_grupo_2", "r = 1 (con W2)", {"salario": "W2", "r1_gg2": True})]
ROBUSTEZ = {"paises": ("paises",), "salario": ("salario", "moneda", "r_gran_grupo_2"), "poblacion": ("poblacion", "pesos", "pesos_isco4", "agregacion"), "agentes": ("kappa", "config", "precio", "cache", "costo", "exito", "generador"), "calificadores": ("panel", "d_t", "s")}
COLS = ["H1a", "H1b", "H2a", "H3a", "H3b", "H3c", "H1b_E", "H1b_M", "H3c_E", "H3c_M", "H3c_salario_comun", "H1c_pendiente"] + [f"{x}[{g}]" for g in WE.GR for x in "REM"]
N_FILAS = 1 + len(EJES) + len(DT) * len(SS) * len(SAL) * len(KAP) * len(PANELES)

# robustness_madagascar.csv: (caso, valor de Spec.implausibles). Fuera de la curva de especificaciones.
MADAGASCAR = [("S0: Madagascar excluido", "excluir"), ("Madagascar incluido, salario x 1.000 (factor inferido)", "x_factor"), ("Madagascar incluido, salario publicado sin corregir", "publicado")]
PAISES = [(n, c) for e, n, c in EJES if e == "paises"]

def especificaciones(s0=WE.S0):
    yield "S0", "S0", "S0", s0
    for e, n, c in EJES:
        if e == "panel" and n == s0.panel: n, c = "panel3", {"panel": "panel3"}
        yield "eje", e, n, R(s0, **c)
    for d, s, w, k, p in itertools.product(DT, SS, SAL, KAP, PANELES): yield "nucleo", "nucleo", f"{d}|s={s}|{w}|{k}|{p}", R(s0, dt=d, s=s, salario=w, kappa=k, panel=p)

def curva_especificaciones(m, dec, bloques=("S0", "eje", "nucleo")):
    F, memo = [], {}
    for b, e, n, sp in especificaciones(m.s0):
        if b not in bloques: continue
        f = {"bloque": b, "eje": e, "etiqueta": n, **{k: v for k, v in dataclasses.asdict(sp).items() if k not in ("tareas", "asalariados", "implausibles")}, "estado": "ok", "nota": ""}
        f["s"] = "por nivel" if sp.s is None else f"{sp.s:.2f}"
        try: x = WE.punto(m, sp, dec, memo); f |= {c: x["est"][c] for c in COLS} | {"n_paises": len(x["PA"].iso), "nota": x["nota"]}
        except WE.NoDisponible as ex: f["estado"] = f"no disponible: {ex}"
        F.append(f)
    return pd.DataFrame(F)

def robustez(T):
    """{nombre: tabla} con S0 en la primera fila; la informalidad nacional se declara sin insumo."""
    o = {k: T[(T.bloque == "S0") | ((T.bloque == "eje") & T.eje.isin(v))][["eje", "etiqueta", "estado", "nota", "n_paises", *COLS]].reset_index(drop=True) for k, v in ROBUSTEZ.items()}
    o["poblacion"].loc[len(o["poblacion"]), ["eje", "etiqueta", "estado"]] = ["informalidad", "definición nacional", "no disponible: sin serie a 2 dígitos en el inventario"]; return o

def origen_ingreso(m, dec):
    """G1-7: R por país con ancla horaria y con mensual/horas, donde existan ambas. Sin los países excluidos de S0."""
    P = WE.tratar_implausibles(m.I["panel"], m.s0.implausibles); amb = P[P.conjunto == "estricto"].groupby("iso3")[["w1_T_horario", "w1_T_mensual"]].apply(lambda z: bool(z.notna().any().all())); c = amb.index[amb]
    if not len(c): return pd.DataFrame(columns=["iso3", "R_horario", "R_mensual"])
    o = {"iso3": c}
    for n in ("horario", "mensual"):
        I2 = dict(m.I); Q = P[P.iso3.isin(c)].copy(); Q["w1_T"] = Q[f"w1_T_{n}"]; I2["panel"] = Q; m2 = copia_panel(m, I2); x = WE.punto(m2, m.s0, dec); o[f"R_{n}"] = pd.Series(x["pais"]["R_T"], index=x["PA"].iso).reindex(c).to_numpy()
    return pd.DataFrame(o)

def copia_panel(m, I2):
    import copy
    q = copy.copy(m); q.I = I2; return q
