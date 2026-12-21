"""Estimandos del preregistro §3 y §5: D, V, R, E, M, curva R_c(κ), κ*_c(q), agregación por grupo y brechas de H1a-H3c. No abre archivos.
Las reglas de costo, viabilidad y κ se importan de cost_model; aquí solo se agregan. Camino rápido: A[o, clase] = Σ_t w_ot d_t y
V_{o,c} = Σ_k A[o,k]·1[κ_k < (1 - s_k) W_{c,o}]; la prueba 3 exige igualdad con el cálculo tarea a tarea de cost_model.
`dec` lleva las decisiones pendientes (WI.DECISIONES): ninguna función les da un valor por defecto."""
import dataclasses
import numpy as np, pandas as pd
import cost_model as CM, wd_inputs as WI

NK = len(WI.CLASES); SUB = NK                      # columna extra: tareas < L2 (solo d_t sin umbral); nunca viables
NIV = WI.NIVEL_CLASE; QS = (.25, .5, .75)
BAJOS, ALTOS = ("bajo", "medio_bajo"), ("medio_alto", "alto")
NULO = {"H1a": .5, "H1b": 0., "H2a": 0., "H3a": 0., "H3b": 0., "H3c": 0.}
DIREC = {"H1a": -1, "H1b": 1, "H2a": -1, "H3a": 1, "H3b": 1, "H3c": -1}   # dirección declarada en §3

@dataclasses.dataclass(frozen=True)
class Spec:
    """Valores por defecto = S0 (prereg §6). No incluye ninguna decisión pendiente."""
    dt: str = "primaria"; s: float | None = None; salario: str = "W0"; moneda: str = "mercado"; poblacion: str = "asalariados"; pesos: str = "personas"; pesos4: str = "adi"
    panel: str = "panel3"; kappa: str = "G2-1"; config: str = "menor_kappa"; precio: float = 1.0; cache: str = "1h"; costo: str = "bruto"; paises: str = "estricto"
    agregacion: str = "simple"; exito: str = "esenciales_accept"; generador: str = "ambos"; r1_gg2: bool = False; tareas: str = "onet"
    asalariados: str = "publicado"      # "por_diferencia": sensibilidad de H3 (PN-3, segunda parte), fuera de la curva de especificaciones
    implausibles: str = "excluir"       # WI.EXCLUSIONES (21 dic 2026): "x_factor" y "publicado" solo para robustness_madagascar.csv
S0 = Spec()
class NoDisponible(Exception): """Eje del preregistro sin insumo: se reporta como 'no disponible', no se sustituye."""

# ---------- tareas
def d_tarea(nivel, share, dt, pa15):
    n, a = np.asarray(nivel), np.asarray(share, float) / 100
    if dt == "primaria": return (n >= 2) * a
    if dt == "L2+": return (n >= 2) * 1.0
    if dt == "L3": return (n == 3) * 1.0
    if dt == "a_sin_umbral": return a if pa15 == "no_viables" else (n >= 2) * a
    raise ValueError(dt)

def miembros(panel):
    """Calificadores de un panel de 3 o de 2."""
    if panel == "panel3": return WI.PANEL
    if panel.startswith("sin_") and panel[4:] in WI.PANEL: return tuple(r for r in WI.PANEL if r != panel[4:])
    raise ValueError(panel)

def panel_calificadores(L, S, M, quienes):
    """3: mediana (§6). 2: nivel = mínimo, share y minutos = mediana (P04-1, 18 dic 2026). 1: el propio."""
    j = [WI.PANEL.index(r) for r in quienes]
    return (L[:, j].min(1) if len(j) == 2 else np.median(L[:, j], 1).astype(int)), np.median(S[:, j], 1), np.median(M[:, j], 1)

class Motor:
    """Índices y matrices fijas de un conjunto de entradas. fallido: calificador que no supera el test-retest (prereg §6); S0 pasa a los dos restantes
    y todo panel que lo incluya queda como sensibilidad."""
    def __init__(s, I, fallido=None):
        if fallido is not None and fallido not in WI.PANEL: raise ValueError(fallido)
        s.fallido = fallido; s.s0 = S0 if fallido is None else dataclasses.replace(S0, panel=f"sin_{fallido}"); s.sin_dato = {}
        s.I = I; R = I["ratings"]; s.ids = np.sort(I["consenso"].task_id.to_numpy()); s.n = len(s.ids)
        piv = {c: R.pivot(index="task_id", columns="rater", values=c).reindex(s.ids)[list(WI.PANEL)].to_numpy() for c in ("level", "share", "minutes")}
        s.L, s.S, s.M = piv["level"].astype(int), piv["share"].astype(float), piv["minutes"].astype(float)
        X = I["tareas_meta"].set_index("task_id").reindex(s.ids); s.tipo = pd.Index(WI.TIPOS).get_indexer(X.tipo_actividad); s.cortes = WI.cortes_tercil(I["clases"])
        s.soc_t = pd.factorize(X.onet_soc, sort=True)[0]
        L = I["enlaces"]; B = L[~L.imputado]; s.base4 = np.sort(B.isco08.unique()); s.o, s.t = np.searchsorted(s.base4, B.isco08), np.searchsorted(s.ids, B.task_id); s.w = B.w_ot.to_numpy(float)
        s.enl = pd.DataFrame({"soc": B.soc.to_numpy(), "isco": B.isco08.to_numpy()}); U = s.enl.drop_duplicates().sort_values(["soc", "isco"]).reset_index(drop=True); s.par = U
        s.l2par = pd.MultiIndex.from_frame(U).get_indexer(pd.MultiIndex.from_frame(s.enl))
        P = I["pesos4"].sort_values("isco08"); Q = np.zeros((len(P), len(s.base4))); D = L.drop_duplicates(["isco08", "isco_origen"])
        Q[np.searchsorted(P.isco08.to_numpy(), D.isco08), np.searchsorted(s.base4, D.isco_origen)] = 1; Q /= Q.sum(1, keepdims=True)
        s.occ = np.array(sorted(P.isco2.unique()) + [f"{a}_" for a in sorted(P.isco1.unique())], dtype=object); s.ag = {}
        for k in ("w_oes_us", "w_geih_co", "w_equal"):     # respaldo del ADI: pesos iguales si el subgrupo no tiene peso
            v = P[k].to_numpy(float); G = np.array([(P.isco2 if o[1] != "_" else P.isco1).to_numpy() == (o if o[1] != "_" else o[0]) for o in s.occ])
            Z = np.where((G * v).sum(1, keepdims=True) > 1e-12, G * v, G * 1.0); s.ag[k] = Z / Z.sum(1, keepdims=True) @ Q
        s._pares = None
    def consenso(s, panel):
        if panel == "adi":
            if "adi" not in s.I: raise NoDisponible("falta el consenso del ADI v2026.1")
            a = s.I["adi"].set_index("task_id").reindex(s.ids); return a.nivel.to_numpy(int), a.share.to_numpy(float), a.minutos.to_numpy(float)
        if panel == "haiku":
            if "haiku" not in s.I: raise NoDisponible("faltan las calificaciones de Haiku 5.5 del ADI v2026.1")
            a = s.I["haiku"].set_index("task_id").reindex(s.ids); s.sin_dato["haiku"] = a.nivel.isna().to_numpy(); a = a.fillna(0); return a.nivel.to_numpy(int), a.share.to_numpy(float), a.minutos.to_numpy(float)   # sin dato: nivel 0; PN-7 decide si además sale del denominador
        q = ("gemma",) if panel == "solo_gemma" else miembros(panel)
        return panel_calificadores(s.L, s.S, s.M, q)
    def clase(s, nivel, minutos): return WI.codigo_clase(nivel, minutos, s.tipo, s.cortes)
    def matriz(s, nivel, share, minutos, dt, dec, mult=None):
        """{esquema de pesos: A (ocupación x clase, con la columna SUB)}. mult: factor por enlace (capas 1 y 2 del bootstrap)."""
        k = s.clase(nivel, minutos); k = np.where(k < 0, SUB, k); w = s.w if mult is None else s.w * mult; m = len(s.base4)
        den = np.bincount(s.o, w, m); d = d_tarea(nivel, share, dt, dec["pa15"])
        if (den <= 0).any(): raise ValueError("ISCO-4 sin peso en la extracción")
        A4 = np.bincount(s.o * (NK + 1) + k[s.t], w * d[s.t], m * (NK + 1)).reshape(m, NK + 1) / den[:, None]
        return {e: B @ A4 for e, B in s.ag.items()}
    def pares(s, esquema):
        """Pares (ocupación, tarea, peso) ya agregados, ordenados por ocupación: camino directo y κ por tarea."""
        if s._pares is None: s._pares = {}
        if esquema not in s._pares:
            B = s.ag[esquema]; o, e = np.nonzero(B[:, s.o]); t = s.t[e]; w = B[o, s.o[e]] * s.w[e]
            c, inv = np.unique(o * s.n + t, return_inverse=True); s._pares[esquema] = (c // s.n, c % s.n, np.bincount(inv, w))
        return s._pares[esquema]

# ---------- κ
def preparar_ejecuciones(J, exito="esenciales_accept", cache="1h", costo="bruto", generador="ambos", config="menor_kappa"):
    J = J[~J.excluida.astype(bool)]
    if generador != "ambos": J = J[J.generador == generador]
    if config != "menor_kappa": J = J[J.config == config]
    c = J[f"costo_{costo}_{cache}"].to_numpy(float)
    if np.isnan(c).any(): raise NoDisponible(f"costo_{costo}_{cache} no medido")
    falla = J.agoto_30min.astype(bool) | J.entrega_ausente.astype(bool)      # §5: fallo en cualquier criterio
    ok = [not f and CM.exito(a, b, v, exito if exito in CM.CRITERIOS_EXITO else "esenciales_accept") for f, a, b, v in zip(falla, J.checks, J.esenciales, J.accept)]
    return pd.DataFrame({"task_id": J.task_id.to_numpy(), "clase": J.clase.to_numpy(), "config": J.config.to_numpy(), "generador": J.generador.to_numpy(), "costo": c, "exito": ok,
                         "h_inst": CM.h_inst(J.hinst_min_openai, J.hinst_min_gemma)})

def kappas(E, umbral=CM.UMBRAL_EXITO):
    """(vector κ en el orden de WI.CLASES, tabla por clase y configuración, tabla elegida). Clase sin ejecuciones -> inf."""
    kc = CM.kappa_clase(E, umbral); el = CM.elegir_config(kc); return el.set_index("clase").kappa.reindex(WI.CLASES).fillna(np.inf).to_numpy(float), kc, el

# ---------- salarios y panel
def salarios(P, regla, r, moneda="mercado", r1_gg2=False):
    """W_{c,o2} en US$/hora para T, M y F. W0 uniforme; W2 = W1·r renormalizado con el empleo asalariado para reproducir el dato de 1 dígito;
    gran grupo 6 siempre W0 (G1-6)."""
    a = "w1ppa_" if moneda == "ppa" else "w1_"; out = {}
    rr = np.ones(len(P)) if regla == "W0" else P.isco2.map(r).fillna(1.0).to_numpy(float)
    if regla not in ("W0", "W2"): raise NoDisponible(f"{regla}: exploratoria, sin microdatos")
    rr = np.where((P.isco1 == "6") | (r1_gg2 & (P.isco1 == "2")), 1.0, rr); k = [P.iso3.to_numpy(), P.isco1.to_numpy()]
    for g in "TMF":
        e = P[f"asal_{g}"].fillna(0).to_numpy(float); s = pd.Series(e).groupby(k).transform("sum").to_numpy(); m = pd.Series(e * rr).groupby(k).transform("sum").to_numpy()
        f = np.where(s > 0, rr * s / np.where(m > 0, m, 1), 1.0); out[g] = P[a + g].to_numpy(float) * f
    return out

def horas(P, base, regla):
    """Horas por celda (sensibilidad del §5). PN-6: 'todo_o_nada' anula la sensibilidad si falta alguna; 'respaldo_1_digito' usa las horas a 1 dígito del mismo país
    y, si una celda con empleo tampoco las tiene, ese país sale de la sensibilidad. Devuelve (panel, nota con los conteos)."""
    K = [f"horas_{g}" for g in "TMF"]
    if regla == "todo_o_nada":
        if not P[K].notna().all().all(): raise NoDisponible("faltan horas a 2 dígitos")
        return P, ""
    if regla != "respaldo_1_digito": raise WI.Rechazo("PN-6 sin fijar: regla para horas faltantes a 2 dígitos")
    P = P.copy(); e = {g: P[base + g].fillna(0) > 0 for g in "TMF"}; e["T"] |= (P[["inf", "formal"]].fillna(0) > 0).any(axis=1); n, falta = 0, np.zeros(len(P), bool)
    for g in "TMF": v = P[f"horas_{g}"]; w = v.fillna(P[f"horas1_{g}"]); n += int((e[g] & v.isna() & w.notna()).sum()); falta |= (e[g] & w.isna()).to_numpy(); P[f"horas_{g}"] = w.fillna(0)   # sin empleo, las horas no cuentan
    fuera = sorted(P.iso3[falta].unique()); P = P[~P.iso3.isin(fuera)]
    if not len(P): raise NoDisponible("ningún país tiene horas")
    return P, f"celdas con horas a 1 dígito: {n}; países sin horas: {', '.join(fuera) or 'ninguno'}"

def completar_por_diferencia(P):
    """Sensibilidad de H3 (PN-3, segunda parte; 19 dic 2026): si falta exactamente un sexo y el total y el otro sexo están publicados, asalariados del sexo que falta = máx(total - otro sexo, 0).
    No toca el total ni las celdas sin ninguno o con los dos sexos. Devuelve (panel, {'celdas_M', 'celdas_F', 'paises'})."""
    P = P.copy(); f = {g: P[f"asal_falta_{g}"].to_numpy(bool) for g in "TMF"}; n, tocados = {}, np.zeros(len(P), bool)
    for g, o in (("M", "F"), ("F", "M")):
        c = f[g] & ~f[o] & ~f["T"]; P[f"asal_{g}"] = np.where(c, np.maximum(P.asal_T - P[f"asal_{o}"], 0), P[f"asal_{g}"]); n[f"celdas_{g}"] = int(c.sum()); tocados |= c
    return P, n | {"paises": sorted(P.iso3[tocados].unique())}

def tratar_implausibles(P, regla):
    """Países de WI.EXCLUSIONES: fuera ('excluir'), con todos sus salarios (w1_* y w1ppa_*) por el factor inferido ('x_factor') o tal como se publican ('publicado')."""
    if regla not in WI.IMPLAUSIBLES: raise ValueError(regla)
    if regla == "excluir": return P[~P.iso3.isin(list(WI.EXCLUSIONES))]
    if regla == "publicado": return P
    P = P.copy(); K = [c for c in P if c.startswith(("w1_", "w1ppa_"))]; P[K] = P[K].mul(P.iso3.map({c: x["factor_sensibilidad"] for c, x in WI.EXCLUSIONES.items()}).fillna(1.0), axis=0); return P

class PanelArr:
    """Panel en matrices país x ocupación para una especificación."""
    def __init__(s, m, sp, dec):
        P = m.I["panel"]; c = P.conjunto.eq("estricto")
        if sp.paises == "98": c |= P.conjunto.eq("solo_anyyear")
        elif sp.paises == "con_1d": c |= P.conjunto.eq("un_digito")
        elif sp.paises == "sin_tstar": c &= ~(P.f_tstar | P.f_lbn).astype(bool)
        elif sp.paises == "sin_inflacion": c &= ~P.f_inflacion50.astype(bool)
        elif sp.paises == "solo_horario": c &= P.origen.eq("horario")
        elif sp.paises != "estricto": raise ValueError(sp.paises)
        P = tratar_implausibles(P[c], sp.implausibles)
        if sp.paises in ("98", "con_1d") and (P.conjunto == "estricto").all(): raise NoDisponible("el panel no trae esos países")
        if dec["pa9"] != "excluir": raise NotImplementedError("PA-9")
        base = "asal_" if sp.poblacion == "asalariados" else "emp_"; s.nota = ""; s.completado = None
        if sp.asalariados == "por_diferencia": P, s.completado = completar_por_diferencia(P)
        elif sp.asalariados != "publicado": raise ValueError(sp.asalariados)
        if sp.pesos == "horas": P, s.nota = horas(P, base, dec["pn6"])
        C = P.drop_duplicates("iso3").sort_values("iso3"); s.iso = C.iso3.to_numpy(); s.grupo = C.grupo.to_numpy(); s.origen = C.origen.to_numpy()
        i, j = np.searchsorted(s.iso, P.iso3), pd.Index(m.occ).get_indexer(P.isco2); s.shape = (len(s.iso), len(m.occ))
        if (j < 0).any(): raise ValueError("ocupación del panel sin exposición")
        def mat(v, vacio): z = np.full(s.shape, vacio); z[i, j] = v; return z
        h = lambda g: P[f"horas_{g}"].to_numpy(float) if sp.pesos == "horas" else 1.0
        s.e = {g: mat(np.nan_to_num(P[base + g].to_numpy(float)) * h(g), 0.0) for g in "TMF"}; s.e |= {g: mat(np.nan_to_num(P[c].to_numpy(float)) * h("T"), 0.0) for g, c in (("I", "inf"), ("N", "formal"))}
        if (s.e["T"].sum(1) <= 0).any(): raise NoDisponible(f"sin empleo ({sp.poblacion}) en {list(s.iso[s.e['T'].sum(1) <= 0])[:5]}")
        if sp.moneda == "ppa" and P.w1ppa_T.isna().all(): raise NoDisponible("sin PPA")
        s.W = {g: mat(v, np.nan) for g, v in salarios(P, sp.salario, m.I["oews"].set_index("isco2").r, sp.moneda, sp.r1_gg2).items()}
        s.sub = {"todos": np.ones(len(C), bool), "h2a": C.f_h2a.to_numpy(bool), "h3c": C.f_h3c.to_numpy(bool)}
        esq = {"adi": np.where(s.grupo == "alto", "w_oes_us", "w_geih_co"), "iguales": np.full(len(C), "w_equal"), "oes": np.full(len(C), "w_oes_us")}[sp.pesos4]; s.esq = esq   # G1-10
        s.peso = np.ones(len(C)) if sp.agregacion == "simple" else s.e["T"].sum(1)
        e, W = s.e["T"] * ~np.isnan(s.W["T"]), np.nan_to_num(s.W["T"])
        s.wmed = (e * W).sum(1) / e.sum(1) if dec["pa10"] == "ponderada" else np.array([np.nanmean(x[a > 0]) for x, a in zip(s.W["T"], s.e["T"])])
    def apilar(s, A): return np.stack([A[k] for k in s.esq])     # país x ocupación x clase

# ---------- evaluación por país
def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"): return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

def v_clase(Ac, k, s):
    """Función W (país x ocupación) -> Σ_k A·1[viable], con κ por clase."""
    return lambda W: (Ac[..., :NK] * CM.viable(k, np.nan_to_num(W)[..., None], NIV, s)).sum(-1)

def v_tarea(m, PA, kt, d, nivel, s):
    """Igual, con κ por tarea (κ/a_t y v0)."""
    def f(W):
        W = np.nan_to_num(W); out = np.zeros(PA.shape)
        for e in np.unique(PA.esq):
            o, t, w = m.pares(e); c = PA.esq == e; ok = CM.viable(kt[t], W[c][:, o], nivel[t], s) & (nivel[t] >= 2); z = w * d[t] * ok; ini = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
            q = np.zeros((c.sum(), PA.shape[1])); q[:, o[ini]] = np.add.reduceat(z, ini, axis=1); out[c] = q
        return out
    return f

def evaluar(PA, Ac, fin, v):
    """Vectores por país. Ac: país x ocupación x clase; fin: 1[κ finito] por clase; v: función de viabilidad."""
    d, f = Ac.sum(-1), (Ac[..., :NK] * fin).sum(-1); R = {}
    for g in "TMFIN": R[f"D_{g}"] = _div((PA.e[g] * d).sum(1), PA.e[g].sum(1))
    for n, g, W in (("T", "T", "T"), ("M", "M", "M"), ("F", "F", "F"), ("Mcom", "M", "T"), ("Fcom", "F", "T")):
        w = PA.W[W]; e = PA.e[g] * ~np.isnan(w); D, F, V = (e * d).sum(1), (e * f).sum(1), (e * v(w)).sum(1)   # PA-9 'excluir': sin ingreso, fuera de D y V
        R[f"R_{n}"], R[f"E_{n}"], R[f"M_{n}"], R[f"cob_{n}"] = _div(V, D), _div(F, D), _div(V, F), _div(e.sum(1), PA.e[g].sum(1))
        R[f"Dcub_{n}"], R[f"V_{n}"] = _div(D, e.sum(1)), _div(V, e.sum(1))      # D y V sobre el empleo con ingreso: R = V / Dcub en cada país
    return R

def curva(PA, Ac, s=None, rejilla=CM.REJILLA_D4):
    """R_c(κ): país x punto de la rejilla, mismo κ absoluto para todas las tareas (D4). No usa ejecuciones de agentes."""
    n = np.array([2, 3]); A = np.stack([Ac[..., :NK][..., NIV == x].sum(-1) for x in n], -1); W = PA.W["T"]; e = PA.e["T"] * ~np.isnan(W); D = (e * Ac.sum(-1)).sum(1)
    eA = e[..., None] * A; u = np.nan_to_num(W)[..., None]
    return _div(np.stack([(eA * CM.viable(x, u, n, s)).sum((1, 2)) for x in rejilla], 1), D[:, None])

def kappa_estrella(Rg, q, rejilla=CM.REJILLA_D4):
    """Versión por filas de cost_model.kappa_estrella (igualdad exigida en la prueba 2)."""
    ok = np.atleast_2d(Rg) >= q; return np.where(ok.any(1), np.where(ok, rejilla, -np.inf).max(1), np.nan)

def mediana_kappa(k, n=None):
    """Mediana de κ*_c entre países (n: multiplicidad). Un país sin valor tiene κ* por debajo de la rejilla: cuenta como el menor; si la mediana cae ahí, nan."""
    k = np.where(np.isnan(k), -np.inf, k); k = k if n is None else np.repeat(k, np.asarray(n).astype(int)); m = np.median(k) if len(k) else np.nan; return float(m) if np.isfinite(m) else np.nan

# ---------- agregación entre países
def media(x, w, sel):
    ok = sel & ~np.isnan(x) & (w > 0); return float((w[ok] * x[ok]).sum() / w[ok].sum()) if ok.any() else np.nan

def media_grupo(x, w, grupo, gs, dec):
    if len(gs) == 1 or dec["pa8"] == "union": return media(x, w, np.isin(grupo, gs))
    return float(np.mean([media(x, w, grupo == g) for g in gs]))

GR = {**{g: (g,) for g in WI.GRUPOS}, "bajo+medio_bajo": BAJOS, "medio_alto+alto": ALTOS}
def estimandos(R, PA, dec, n=None):
    """Todos los escalares. n: {'todos','h2a','h3c'} -> veces que sale cada país (capa 4); None = muestra original."""
    n = n or {k: v.astype(float) for k, v in PA.sub.items()}; w = {k: v * PA.peso for k, v in n.items()}; g = PA.grupo; o = {}
    mg = lambda x, gs, k="todos": media_grupo(x, w[k], g, gs, dec)
    def M(suf, gs, k="todos"): return mg(R["M_" + suf], gs, k) if dec["pa6"] == "media_Mc" else float(_div(np.float64(mg(R["R_" + suf], gs, k)), np.float64(mg(R["E_" + suf], gs, k))))
    for k, gs in GR.items(): o[f"D[{k}]"], o[f"R[{k}]"], o[f"E[{k}]"], o[f"M[{k}]"] = mg(R["D_T"], gs), mg(R["R_T"], gs), mg(R["E_T"], gs), M("T", gs); o[f"Dcub[{k}]"], o[f"V[{k}]"] = mg(R["Dcub_T"], gs), mg(R["V_T"], gs)
    b = "bajo+medio_bajo"; o["H1a"] = o[f"R[{b}]"]
    for x, y in (("H1b", "R"), ("H1b_E", "E"), ("H1b_M", "M")): o[x] = o[f"{y}[alto]"] - o[f"{y}[{b}]"]
    x, y, c = np.log(PA.wmed), R["R_T"], n["todos"]; ok = np.isfinite(x) & np.isfinite(y) & (c > 0); mx, my = (np.average(z[ok], weights=c[ok]) if ok.any() else np.nan for z in (x, y)); sx = (c[ok] * (x[ok] - mx) ** 2).sum()
    o["H1c_pendiente"] = float((c[ok] * (x[ok] - mx) * (y[ok] - my)).sum() / sx) if sx > 0 else np.nan
    o["H2a"] = media(R["D_I"] - R["D_N"], w["h2a"], w["h2a"] > 0)
    G = R["D_F"] - R["D_M"]; o["H3a"] = mg(G, ALTOS); o["G[bajo+medio_bajo]"], o["G[bajo]"] = mg(G, BAJOS), mg(G, ("bajo",)); o["H3b"] = o["H3a"] - o["G[bajo+medio_bajo]"]; o["H3b_solo_bajo"] = o["H3a"] - o["G[bajo]"]
    h = w["h3c"]; t = h > 0; dif = lambda p, a="F", b="M": media(R[f"{p}_{a}"] - R[f"{p}_{b}"], h, t)
    o["H3c"], o["H3c_E"], o["H3c_salario_comun"] = dif("R"), dif("E"), dif("R", "Fcom", "Mcom")
    o["H3c_M"] = dif("M") if dec["pa6"] == "media_Mc" else M("F", WI.GRUPOS, "h3c") - M("M", WI.GRUPOS, "h3c") if dec["pa8"] == "union" else np.nan
    return o

def curvas_grupo(Rk, PA, dec, n=None):
    """Media simple de las curvas de los países del grupo. {grupo: vector en la rejilla}."""
    w = (n["todos"] if n else np.ones(len(PA.iso))) * PA.peso; ok = ~np.isnan(Rk[:, 0]); f = lambda gs: (lambda z: z @ np.nan_to_num(Rk) / z.sum() if z.sum() > 0 else np.full(Rk.shape[1], np.nan))(w * ok * np.isin(PA.grupo, gs))
    return {k: f(gs) if len(gs) == 1 or dec["pa8"] == "union" else np.mean([f((g,)) for g in gs], 0) for k, gs in GR.items()}

# ---------- punto
def umbral_de(sp): return None if sp.exito == "sin_umbral" else CM.UMBRAL_EXITO
def punto(m, sp, dec, cache=None):
    """Estimación puntual de una especificación. Devuelve dict con estimandos, vectores por país y piezas intermedias."""
    if sp.tareas != "onet": raise NoDisponible("ESCO: descarga manual pendiente")
    memo = {} if cache is None else cache
    def una(clave, f):
        if clave not in memo: memo[clave] = f()
        return memo[clave]
    PA = una(("pa", sp.salario, sp.moneda, sp.poblacion, sp.pesos, sp.pesos4, sp.paises, sp.agregacion, sp.r1_gg2, sp.asalariados, sp.implausibles), lambda: PanelArr(m, sp, dec))
    niv, sh, mi = una(("c", sp.panel), lambda: m.consenso(sp.panel)); f = m.sin_dato.get(sp.panel); fuera = f is not None and f.any() and dec["pn7"] == "excluir"
    if fuera and sp.kappa in ("v0", "por_a"): raise NotImplementedError("κ por tarea con tareas sin calificación")
    A = una(("A", sp.panel, sp.dt), lambda: m.matriz(niv, sh, mi, sp.dt, dec, (~f)[m.t].astype(float) if fuera else None)); Ac = PA.apilar(A)
    kb, kc, el = una(("k", sp.exito, sp.cache, sp.costo, sp.generador, sp.config), lambda: kappas(preparar_ejecuciones(m.I["ejecuciones"], sp.exito, sp.cache, sp.costo, sp.generador, sp.config), umbral_de(sp)))
    el = el.assign(kappa=el.kappa * sp.precio); kb = kb * sp.precio
    if sp.kappa in ("G2-1", "x3", "x10"): k = kb * {"G2-1": 1, "x3": 3, "x10": 10}[sp.kappa]; v = v_clase(Ac, k, sp.s)
    else:
        d = d_tarea(niv, sh, sp.dt, dec["pa15"]); cl = np.array(WI.CLASES + ("<L2",), dtype=object)[m.clase(niv, mi)]; T = pd.DataFrame({"clase": cl, "share": sh, "minutos": mi}); c0 = None; k = kb
        if sp.kappa == "v0":
            E = preparar_ejecuciones(m.I["ejecuciones"], sp.exito, sp.cache, sp.costo, sp.generador, sp.config); cf = el.set_index("clase").config
            c0 = T.clase.map({x: CM.costo_por_logro(*(lambda q: (q.costo, q.exito))(E[(E.clase == x) & (E.config == cf[x])])) * sp.precio for x in cf.index[cf.notna()]}).fillna(np.inf)
        v = v_tarea(m, PA, CM.kappa_tareas(T, el, sp.kappa, c0), d, niv, sp.s)
    R = evaluar(PA, Ac, np.isfinite(k), v)
    nota = "; ".join(x for x in (PA.nota, "" if f is None else f"tareas sin calificación válida: {int(f.sum())} ({dec['pn7']})") if x)
    return {"nota": nota, "est": estimandos(R, PA, dec), "pais": R, "PA": PA, "Ac": Ac, "kappa": k, "kc": kc, "elegida": el}
