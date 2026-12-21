"""Modelo de costos y regla de viabilidad (D2, D3, D4, D15). Solo funciones: este módulo NO lee salarios ni datos de países.
Se prueba con datos sintéticos (analysis/test_cost_model.py). Usarlo con salarios reales es estimar H1-H3: solo después del preregistro (G2).

Notación v0 (D2, hoy solo sensibilidad): c_t = costo del agente por instancia LOGRADA (US$) = costo medio por ejecución / tasa de éxito;
a_t = share_delegable/100; h_t = minutos_humanos/60; kappa_t = c_t / (a_t * h_t) en US$ por hora humana sustituida.
Primaria desde G2-1: kappa_k por clase = sum costo / sum(exito * h_inst), ver kappa_clase() abajo.
Viable en (c, o) si kappa_t < (1 - s) * W_{c,o}; s = fracción del salario reservada a supervisión.
"""
from __future__ import annotations
import numpy as np, pandas as pd

S_PRIMARIO = {2: 0.30, 3: 0.10}          # D2: L2 revisar y corregir; L3 asignar y aceptar (supuesto de diseño, sin fuente empírica)
S_SENSIBILIDAD = (0.10, 0.20, 0.30, 0.50)  # D2: s uniforme

def costo_ejecucion(uso: dict, precio: pd.Series, cache: bool = True) -> float:
    """US$ de una ejecución a precio de lista. uso: tokens input (sin caché), cache_read, cache_write_corta, cache_write_larga, output
    (los de razonamiento cuentan como output). precio: fila de data/processed/price_table.csv (US$/MTok).
    cache=False valora todos los tokens de entrada al precio base de entrada (escenario sin caché de D10)."""
    g = lambda k: float(uso.get(k, 0) or 0)
    p = lambda k: float(precio[k]) if pd.notna(precio.get(k)) else float(precio["entrada"])
    if not cache:
        tin = g("input") + g("cache_read") + g("cache_write_corta") + g("cache_write_larga")
        return (tin * float(precio["entrada"]) + g("output") * float(precio["salida"])) / 1e6
    return (g("input") * float(precio["entrada"]) + g("cache_read") * p("cache_lectura") + g("cache_write_corta") * p("cache_escritura_corta")
            + g("cache_write_larga") * p("cache_escritura_larga") + g("output") * float(precio["salida"])) / 1e6

def costo_por_logro(costos: np.ndarray, exitos: np.ndarray) -> float:
    """c = costo medio por ejecución / tasa de éxito (D13). Sin éxitos -> inf (la clase no es delegable a ningún precio con esa configuración)."""
    costos, exitos = np.asarray(costos, float), np.asarray(exitos, bool)
    tasa = exitos.mean() if len(exitos) else 0.0
    return float(costos.mean() / tasa) if tasa > 0 else float("inf")

def kappa(c: np.ndarray, share: np.ndarray, minutos: np.ndarray) -> np.ndarray:
    """US$ por hora humana sustituida. share en 0-100, minutos humanos por instancia."""
    a, h = np.asarray(share, float) / 100, np.asarray(minutos, float) / 60
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a * h > 0, np.asarray(c, float) / (a * h), np.inf)

def s_de(nivel: np.ndarray, s: float | None = None) -> np.ndarray:
    """s primario por nivel (s=None) o uniforme."""
    nivel = np.asarray(nivel)
    return np.full(nivel.shape, s, float) if s is not None else np.vectorize(lambda l: S_PRIMARIO.get(int(l), np.nan))(nivel).astype(float)

def viable(k: np.ndarray, salario: np.ndarray, nivel: np.ndarray, s: float | None = None) -> np.ndarray:
    return np.asarray(k, float) < (1 - s_de(nivel, s)) * np.asarray(salario, float)

def razon_viabilidad(w: np.ndarray, d: np.ndarray, es_viable: np.ndarray) -> float:
    """R = V/D para un conjunto de tareas con pesos w (D3): V = sum w d 1[viable], D = sum w d."""
    w, d, v = (np.asarray(x, float) for x in (w, d, es_viable))
    D = (w * d).sum(); return float((w * d * v).sum() / D) if D > 0 else float("nan")

def curva(w, d, k, salario, nivel, rejilla=None, s=None):
    """Sensibilidad de precio: R desplazando el kappa medido por un factor multiplicativo (precio x1, x0,5, x0,1 de D10).
    La curva central de D4 es curva_absoluta()."""
    rejilla = np.geomspace(1e-3, 1e3, 61) if rejilla is None else np.asarray(rejilla)
    return pd.DataFrame({"factor": rejilla, "R": [razon_viabilidad(w, d, viable(np.asarray(k) * f, salario, nivel, s)) for f in rejilla]})

# ---------------------------------------------------------------------------------------------------------------------------
# G2-1 (Fable, 15 dic 2026; precisa D2): kappa por clase k y configuración g como RAZÓN de sumas, con horas de la instancia ejecutada.
#   kappa_{k,g} = sum_i costo_i / sum_i (exito_i * h_inst_i)   sobre las ejecuciones i de la clase k con la configuración g (US$ por hora humana lograda).
#   h_inst = horas humanas de la instancia ejecutada = media geométrica de dos estimaciones ciegas (OpenAI y Gemma), que ven archivos,
#            instrucciones y lista de chequeo, no el entregable.
#   Configuración elegible (G2-4): éxito >= 50 % en la clase; gana la elegible de menor kappa (se reelige en cada extracción del bootstrap).
#   Si ninguna es elegible, la clase no es viable hoy (kappa = inf). Todas las tareas de la clase reciben kappa_k.
#   Supuesto declarado: costo por hora humana constante con la escala de la instancia.
#   Sensibilidades: fórmula v0 (c_t / (a_t h_t)), kappa / a_t, kappa x 3, kappa x 10.
# ---------------------------------------------------------------------------------------------------------------------------
UMBRAL_EXITO = 0.50
REJILLA_D4 = np.geomspace(0.01, 100, 81)   # D4: kappa en [0,01; 100] US$/hora

def h_inst(min_est_a, min_est_b) -> np.ndarray:
    """Horas humanas de la instancia: media geométrica de dos estimaciones en minutos (ambas > 0; si una falta, la otra)."""
    a, b = np.asarray(min_est_a, float), np.asarray(min_est_b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where((a > 0) & (b > 0), np.sqrt(a * b), np.where(a > 0, a, np.where(b > 0, b, np.nan)))
    return g / 60

def kappa_clase(ej: pd.DataFrame, umbral: float | None = UMBRAL_EXITO) -> pd.DataFrame:
    """ej: una fila por ejecución con columnas clase, config, costo (US$), exito (bool), h_inst (horas).
    Devuelve por (clase, config): n, tasa_exito, kappa = sum costo / sum(exito*h_inst) (inf sin éxitos), elegible."""
    e = ej.assign(_lh=ej.exito.astype(float) * ej.h_inst.astype(float))
    g = e.groupby(["clase", "config"]).agg(n=("costo", "size"), tasa_exito=("exito", "mean"), costo=("costo", "sum"), horas_logradas=("_lh", "sum")).reset_index()
    g["kappa"] = np.where(g.horas_logradas > 0, g.costo / g.horas_logradas.where(g.horas_logradas > 0, 1), np.inf)
    # umbral=None: sensibilidad "sin umbral" (G2b-5): toda configuración con algún éxito es elegible; kappa ya penaliza los fallos
    g["elegible"] = (g.horas_logradas > 0) if umbral is None else (g.tasa_exito >= umbral)
    return g

def elegir_config(kc: pd.DataFrame) -> pd.DataFrame:
    """Por clase: la configuración elegible de menor kappa. Sin elegibles -> config None, kappa inf, viable_hoy False."""
    out = []
    for k, g in kc.groupby("clase"):
        el = g[g.elegible & np.isfinite(g.kappa)]
        if len(el): r = el.loc[el.kappa.idxmin()]; out.append({"clase": k, "config": r.config, "kappa": float(r.kappa), "tasa_exito": float(r.tasa_exito), "viable_hoy": True})
        else: out.append({"clase": k, "config": None, "kappa": float("inf"), "tasa_exito": float(g.tasa_exito.max()), "viable_hoy": False})
    return pd.DataFrame(out)

def kappa_tareas(tareas: pd.DataFrame, kc_elegida: pd.DataFrame, variante: str = "G2-1", c_v0: pd.Series | None = None) -> np.ndarray:
    """kappa por tarea. tareas: columnas clase, share (0-100), minutos. variante:
    'G2-1' (primaria: kappa_k de la clase), 'por_a' (kappa_k / a_t), 'x3', 'x10', 'v0' (c_t / (a_t h_t), requiere c_v0 = costo por logro por tarea)."""
    k = tareas.clase.map(kc_elegida.set_index("clase").kappa).astype(float).fillna(np.inf).values
    if variante == "G2-1": return k
    if variante == "por_a":
        a = tareas.share.astype(float).values / 100
        with np.errstate(divide="ignore"): return np.where(a > 0, k / a, np.inf)
    if variante == "x3": return k * 3
    if variante == "x10": return k * 10
    if variante == "v0": return kappa(c_v0, tareas.share, tareas.minutos)
    raise ValueError(variante)

def curva_absoluta(w, d, salario, nivel, rejilla=REJILLA_D4, s=None) -> pd.DataFrame:
    """D4, estimando central: R(kappa) con el MISMO kappa absoluto (US$/hora) para todas las tareas, sobre la rejilla de D4. No usa agentes."""
    rejilla = np.asarray(rejilla, float); n = len(np.asarray(w))
    return pd.DataFrame({"kappa": rejilla, "R": [razon_viabilidad(w, d, viable(np.full(n, x), salario, nivel, s)) for x in rejilla]})

def kappa_estrella(curva_abs: pd.DataFrame, q: float) -> float:
    """kappa*(q): mayor kappa de la rejilla con R >= q (R decrece con kappa). nan si ni el menor kappa alcanza q."""
    ok = curva_abs[curva_abs.R >= q]
    return float(ok.kappa.max()) if len(ok) else float("nan")

# ---------------------------------------------------------------------------------------------------------------------------
# G2b-5 (Fable, 15 dic 2026): criterio de éxito. Primario: todas las esenciales + accept del juez. Sensibilidades: accept solo; sin umbral
#   del 50 % (kappa_clase(umbral=None)). Una entrega ausente o que agota los 30 min es fallo (lo marca 03e antes de llamar al juez).
# G2b-1: capacidad y salario. E = sum w d 1[kappa finito] / D (fracción de la exposición en clases con alguna configuración elegible);
#   M = R / E (parte de esa exposición viable a salarios locales). Si E = 0, M no está definida (nan).
# ---------------------------------------------------------------------------------------------------------------------------
CRITERIOS_EXITO = ("esenciales_accept", "accept")

def exito(checks, esenciales, accept, criterio: str = "esenciales_accept") -> bool:
    """Éxito de una ejecución a partir del veredicto del juez. checks y esenciales: listas paralelas de bool."""
    if criterio == "accept": return bool(accept)
    if criterio == "esenciales_accept": return bool(accept) and all(bool(c) for c, e in zip(checks, esenciales) if e)
    raise ValueError(criterio)

def capacidad_salario(w, d, k, es_viable) -> dict:
    """R, E y M (G2b-1) para un conjunto de tareas: w pesos, d exposición, k kappa por tarea (inf = clase sin configuración elegible),
    es_viable = 1[viable a salarios locales]. Devuelve {'R', 'E', 'M'}; con D = 0 todo es nan y con E = 0, M = nan."""
    w, d, v = (np.asarray(x, float) for x in (w, d, es_viable)); fin = np.isfinite(np.asarray(k, float)).astype(float)
    D = (w * d).sum()
    if D <= 0: return {"R": float("nan"), "E": float("nan"), "M": float("nan")}
    V, F = (w * d * v).sum(), (w * d * fin).sum()
    return {"R": float(V / D), "E": float(F / D), "M": float(V / F) if F > 0 else float("nan")}
