"""Contratos de entrada, guardas y escritura del análisis (plan 05 §2, §6). ÚNICO módulo de analysis/wd_* que abre archivos.
Dos modos excluyentes:
  prueba : solo lee entradas marcadas PRUEBA_NO_ES_RESULTADO bajo outputs/runs/prep_analysis/ y solo escribe ahí, con sufijo _PRUEBA y marca.
  oficial: rechaza toda entrada marcada; exige outputs/analysis/GATE.json = {"prereg": sha, "codigo": {archivo: sha} de CODIGO, "entradas": {clave: sha} de ENTRADAS}.
Contingencia del prereg §6: `fallido` = calificador que no supera el test-retest. No tiene valor en el código: se declara en la línea de comandos y debe coincidir con agreement.csv.
Las decisiones PA-* y PN-* (DECISIONES) las toma autor principal y constan en docs/decisions.md. El código no da ninguna por hecha: en oficial son argumentos obligatorios y deben coincidir
con ese registro; `prueba` es el valor usado solo con datos sintéticos. PA-1 se comprueba en 04c y 04d, y PN-3 en 04d. PA-18 (DEC_NIVEL_B) se exige solo con --nivel-b (n3=pa18_solo_con_nivel_b).
PN-6 y PN-7 no tienen ni siquiera valor de prueba: sin ellas se detienen los dos modos.
Una carpeta sin run_manifest.json no es una corrida (leer_corrida).
"""
import datetime, importlib.util, json, os, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location("c04a", f"{ROOT}/scripts/04a_consensus.py"); A4 = importlib.util.module_from_spec(_s); _s.loader.exec_module(A4)
Rechazo, MARCA, sha_archivo, bajo, escribir_crudo, limpio, commit = A4.Rechazo, A4.MARCA, A4.sha_archivo, A4.bajo, A4.escribir, A4.limpio, A4.commit

DIR_PRUEBA, GATE, PREREG = "outputs/runs/prep_analysis", "outputs/analysis/GATE.json", "docs/prereg.md"
SHA_PREREG = "778adde31f52cbcf8106901347549bc71b87ef9746023a5a57310893ace28147"
VETO_LECTURA_PRUEBA = ("data", "outputs/api_raw", "outputs/consensus")
VETO_FIJO = ("beamery-study/data/beamery", "beamery-study/docs/beamery_email_status.md")   # nunca, en ningún modo
CODIGO = tuple(f"analysis/{x}.py" for x in ("cost_model", "wd_inputs", "wd_estimands", "wd_bootstrap", "wd_inference", "wd_specs", "wd_level_b", "wd_fig", "wd_run")) + (
    "scripts/03b_agent_sample.py", "scripts/04a_consensus.py", "scripts/04b_agent_sample_new_consensus.py", "scripts/04c_pairs_links.py", "scripts/04d_country_panel.py", "scripts/04e_agent_runs_table.py")
VETO_ESCRITURA = tuple(dict.fromkeys(A4.PROHIBIDOS + ("data", "analysis", "prompts", "outputs/sdi", "outputs/drafts", "outputs/prompts_local", "outputs/api_raw")))
PANEL = A4.PANEL
GRUPOS = ("bajo", "medio_bajo", "medio_alto", "alto")
# Conteos oficiales autorizados por autor principal el 19 dic 2026, 8:22 AM (docs/decisions.md y docs/deviations.md). El preregistro decía 90 (37/28/18/7), 48 (4/22/16/6), 86 y 68;
# cambian por la aplicación de G1-12 (MHL y PSE fuera) y por la regla del año de ingreso con IPC.
PARTICION = {"alto": 37, "medio_alto": 27, "medio_bajo": 17, "bajo": 7}
PARTICION_H2A = {"alto": 4, "medio_alto": 21, "medio_bajo": 15, "bajo": 6}
N_TAREAS, N_PAISES, N_H2A, N_H3C, N_HORARIO, N_MUESTRA = 18796, 88, 46, 85, 66, 300
# Exclusión declarada (autor principal, 21 dic 2026, 12:42 PM UTC-5; docs/decisions.md y docs/deviations.md). Se aplica después de validar la entrada: el panel sigue trayendo 88 estrictos.
# Actúa en wd_estimands.PanelArr, así que alcanza a S0, W2, el bootstrap, las curvas y todos los ejes (también 98, con 1 dígito, solo horario y PPA). También saca al país de H2a y H3c.
# Única excepción: robustness_madagascar.csv, que lo conserva con el salario x factor (inferido, no documentado) y con el salario publicado.
# Criterio (revisión de Fable, 21 dic 2026, posterior a los resultados): se excluye el país cuya serie de ingreso usada da un salario horario medio en US$ de 2024 más de 100 veces menor que el del
# siguiente país más bajo, si la fuente marca ruptura y la serie anterior del mismo país en moneda nacional lo contradice. Comprobado sobre los 100 países del panel v3: solo MDG lo cumple.
# El criterio se declara aquí; no se recalcula en cada corrida. registro_exclusiones solo exige que MDG traiga el año y el origen para los que se comprobó.
EXCLUSIONES = {"MDG": {"pais": "Madagascar", "anio_ingreso": 2022, "origen": "horario", "factor_sensibilidad": 1000.0,
                       "motivo": "criterio: se excluye el país cuya serie de ingreso usada da un salario horario medio en US$ de 2024 más de 100 veces menor que el del siguiente país más bajo, si la fuente marca ruptura y la serie anterior del mismo país en moneda nacional lo contradice. "
                                 "Comprobado sobre los 100 países del panel; solo MDG lo cumple: 0,0008 US$ por hora frente a 0,37 de NGA, el siguiente (unas 463 veces, ponderado por asalariados; 0,31 y unas 381 veces, ponderado por empleo). "
                                 "Fuente: ILOSTAT, serie horaria de 2022 (BX:220, obs_status B), 3,649 ariary por hora (TOTAL) frente a 1.301,211 en 2015 (BA:7423), unas 357 veces menos. Se desconoce la causa y el factor del error",
                       "decision": "autor principal, 21 dic 2026, 12:42 PM (UTC-5), docs/decisions.md", "nota_factor": "el factor 1.000 es un caso ilustrativo inferido, no una corrección estimada ni un dato documentado por ILOSTAT; el salario publicado se puede leer como cota inferior"}}
IMPLAUSIBLES = ("excluir", "x_factor", "publicado")      # excluir = S0
TIPOS = ("informacion_entrada", "interaccion", "procesos_mentales", "produccion_trabajo")
CLASES = tuple(f"L2_{t}_{a}" for t in ("T1", "T2", "T3") for a in TIPOS) + ("L3_T1", "L3_T2T3")   # G2-2: 14 clases
NIVEL_CLASE = np.array([2] * 12 + [3] * 2)
CONFIGS, GENERADORES = ("claude-haiku-5-5", "claude-sonnet-5-5"), ("claude-sonnet-5-5", "gpt-6.2-sol")
COSTOS = tuple(f"costo_{b}_{c}" for b in ("bruto", "neto") for c in ("1h", "5m", "sin"))

# clave: (id, opciones, valor de PRUEBA = recomendación del plan, qué falta decidir). Nada aquí es una decisión.
DECISIONES = {
    "pa2": ("PA-2", ("esperar", "correr_y_rehacer"), "esperar", "si el análisis espera al test-retest de OpenAI y Gemma"),
    "pa3": ("PA-3", ("sorteo", "par_p041", "por_tarea"), "sorteo", "capa 1: unidad del sorteo de calificadores y regla con repetidos"),
    "pa4": ("PA-4", ("onet_soc", "isco4"), "onet_soc", "capa 1: ocupación dentro de la que se remuestrean tareas"),
    "pa5_dirichlet": ("PA-5", ("por_soc", "por_isco"), "por_soc", "capa 2: sobre qué enlaces va la Dirichlet"),
    "pa5_r": ("PA-5", ("fija", "mismo_sorteo"), "fija", "capa 2: si alcanza a la r de OEWS (W2)"),
    "pa6": ("PA-6", ("media_Mc", "cociente"), "media_Mc", "M de un grupo"),
    "pa7_criterio": ("PA-7", ("puntual", "ic_inferior"), "puntual", "regla nula M >= 0,9: con qué se compara"),
    "pa7_grupos": ("PA-7", ("cuatro", "dos"), "cuatro", "regla nula: qué grupos"),
    "pa8": ("PA-8", ("union", "media_de_medias"), "union", "grupos compuestos"),
    "pa9": ("PA-9", ("excluir", "imputar"), "excluir", "gran grupo sin ingreso"),
    "pa10": ("PA-10", ("ponderada", "simple"), "ponderada", "H1c: salario medio del país"),
    "pa11": ("PA-11", ("estudentizado", "sin_estudentizar"), "estudentizado", "Romano-Wolf"),
    "pa12": ("PA-12", ("una_cada_vez", "secuencial"), "una_cada_vez", "descomposición de varianza por capa"),
    "pa13": ("PA-13", ("ejes_y_nucleo", "factorial"), "ejes_y_nucleo", "cruce de la curva de especificaciones"),
    "pa14": ("PA-14", ("clase", "tarea"), "clase", "sensibilidad v0: nivel de c_t"),
    "pa15": ("PA-15", ("no_viables", "fuera"), "no_viables", "a_t sin umbral y tareas < L2"),
    "pa16": ("PA-16", ("base", "reasignada"), "base", "clase de las tareas de la muestra de agentes en la capa 3"),
    "pa17": ("PA-17", ("promedio", "formales", "informales"), "promedio", "H2b: forma de la descomposición"),
    "pa18": ("PA-18", ("descarga_manual", "autorizacion_url"), "descarga_manual", "acceso a la GEIH (Nivel B)"),
    # detectadas al implementar; no están en el plan
    "pn1": ("PN-1", ("BLS", "IBS"), "BLS", "equivalencia SOC-ISCO de los enlaces y de la r de OEWS (prereg: BLS; el archivo que el plan pide reproducir usa IBS)"),
    "pn2": ("PN-2", ("comun", "por_muestra"), "comun", f"capa 4 en H2a ({N_H2A}) y H3c ({N_H3C}): submuestra del sorteo común de {N_PAISES} o sorteo propio"),
    "pn4": ("PN-4", ("mediana_simple", "mediana_empleo"), "mediana_simple", "figura H4: corte entre delegabilidad alta y baja"),
    "pn6": ("PN-6", ("todo_o_nada", "respaldo_1_digito"), None, "pesos por horas: si falta alguna hora a 2 dígitos, sensibilidad 'no disponible', o respaldo con horas a 1 dígito del mismo país"),
    "pn7": ("PN-7", ("excluir", "nivel_0"), None, "panel Haiku: tareas sin calificación válida fuera (pesos renormalizados) o como no delegables"),
}
DEC_NIVEL_B = ("pa18",)                        # N3: solo se exigen si hay celdas del Nivel B
PN3 = ("empleo", "propio", "empleo_cercano")   # opciones de 04d --anio-asalariados; sin valor por defecto
SIN_IMPLEMENTAR = {("pa5_r", "mismo_sorteo"): "exige OEWS por SOC, que no está en las interfaces del plan",
                   ("pa9", "imputar"): "el plan no define la regla de imputación", ("pa13", "factorial"): "inviable según el plan",
                   ("pa14", "tarea"): "c_t por tarea solo existe en la muestra de 300"}
VALORES_PRUEBA = {k: v[2] for k, v in DECISIONES.items() if v[2] is not None}

def exigidas(nivel_b): return [k for k in DECISIONES if nivel_b or k not in DEC_NIVEL_B]
def comprobar_decisiones(dec, nivel_b=True):
    falta = [f"--{k.replace('_', '-')} ({DECISIONES[k][0]}: {DECISIONES[k][3]}; opciones {DECISIONES[k][1]})" for k in exigidas(nivel_b) if dec.get(k) is None]
    if falta: raise Rechazo("decisiones sin fijar, las toma autor principal: " + "; ".join(falta))
    for k, v in dec.items():
        if k not in DECISIONES or v not in DECISIONES[k][1]: raise Rechazo(f"decisión desconocida: {k}={v}")
        if (k, v) in SIN_IMPLEMENTAR: raise Rechazo(f"{DECISIONES[k][0]} {k}={v} no está implementada: {SIN_IMPLEMENTAR[k, v]}")
    return dec

def registrada(ident, clave, valor, texto):
    """¿Hay una línea de decisions.md con el id y 'clave=valor'?"""
    return any(re.search(rf"\b{ident}\b", l) and re.search(rf"\b{clave}={valor}\b", l) for l in texto.splitlines())

def decisiones_fechadas(dec, texto):
    """Oficial: cada PA/PN debe constar, con su valor, en una línea de docs/decisions.md con el formato '**PA-3** ... pa3=sorteo'."""
    falta = [f"{DECISIONES[k][0]} ({k}={v})" for k, v in dec.items() if not registrada(DECISIONES[k][0], k, v, texto)]
    if falta: raise Rechazo(f"decisiones no registradas en docs/decisions.md: {falta}")

# ---------- rutas y escritura
def _real(p): return os.path.realpath(p if os.path.isabs(p) else os.path.join(ROOT, p))
def vetada(p): q = os.path.normpath(os.path.join(ROOT, os.path.expanduser(p))).casefold() + "/"; return any(f"/{v}/" in q for v in VETO_FIJO)
def comprobar_lectura(p, oficial):
    if vetada(p): raise Rechazo("ruta vetada (datos bajo acuerdo de confidencialidad)")      # antes de resolver enlaces
    r, base = _real(p), os.path.realpath(ROOT)
    if vetada(r): raise Rechazo("ruta vetada (datos bajo acuerdo de confidencialidad)")
    if oficial: return r          # data/raw son enlaces declarados; el hash lo controla GATE.json
    if not bajo(r, base): raise Rechazo(f"modo prueba: ruta fuera del repositorio: {p}")
    for v in VETO_LECTURA_PRUEBA:
        if bajo(r, f"{base}/{v}") or bajo(os.path.normpath(os.path.join(ROOT, p)), f"{ROOT}/{v}"): raise Rechazo(f"modo prueba: no se leen datos reales ({v}): {p}")
    if not bajo(r, f"{base}/{DIR_PRUEBA}"): raise Rechazo(f"modo prueba: solo se lee bajo {DIR_PRUEBA}: {p}")
    return r

def comprobar_salida(out, oficial):
    r, base = _real(out), os.path.realpath(ROOT); lit = os.path.normpath(out if os.path.isabs(out) else f"{ROOT}/{out}")
    if not bajo(r, base): raise Rechazo(f"salida fuera del repositorio: {out}")
    for v in VETO_ESCRITURA:
        if bajo(r, f"{base}/{v}") or bajo(lit, f"{ROOT}/{v}"): raise Rechazo(f"salida en carpeta protegida ({v}): {out}")
    en_prueba = bajo(r, f"{base}/{DIR_PRUEBA}")
    if not oficial and not en_prueba: raise Rechazo(f"modo prueba: solo se escribe bajo {DIR_PRUEBA}")
    if oficial and (en_prueba or not bajo(r, f"{base}/outputs/analysis") or r == f"{base}/outputs/analysis"): raise Rechazo("oficial: se escribe en una subcarpeta de outputs/analysis")
    return r

class Salida:
    """Escribe con marca en prueba; nunca sobrescribe."""
    def __init__(s, out, oficial):
        s.dir, s.oficial, s.hashes = comprobar_salida(out, oficial), oficial, {}; os.makedirs(s.dir, exist_ok=True)
    def ruta(s, nombre):
        f = f"{s.dir}/{A4.nombre(nombre, not s.oficial)}"
        if os.path.lexists(f): raise Rechazo(f"ya existe, no se sobrescribe: {f}")
        return f
    def _fin(s, f): s.hashes[os.path.basename(f)] = sha_archivo(f); return f
    def tabla(s, nombre, df, latex=False):
        f = s.ruta(nombre); escribir_crudo(f, df if s.oficial else df.assign(**{MARCA: True})); s._fin(f)
        if latex: s.texto(os.path.splitext(nombre)[0] + ".tex", tabla_latex(df))
    def json(s, nombre, o): f = s.ruta(nombre); escribir_crudo(f, o if s.oficial else {MARCA: True, **o}); return s._fin(f)
    def texto(s, nombre, t):
        f = s.ruta(nombre)
        with open(f, "x") as fh: fh.write(t if s.oficial else f"% {MARCA}\n{t}")
        return s._fin(f)
    def binario(s, nombre, b):
        f = s.ruta(nombre)
        with open(f, "xb") as fh: fh.write(b)
        return s._fin(f)

def tabla_latex(df):
    """Tabla editable, sin líneas verticales ni sombreado (guía de WD)."""
    esc = lambda x: re.sub(r"([_%&#$])", r"\\\1", str(x))
    def c(x):
        if isinstance(x, (bool, np.bool_)): return "yes" if x else "no"
        if isinstance(x, (float, np.floating)): return "--" if np.isnan(x) else r"$\infty$" if np.isinf(x) else f"{x:.3f}"
        return "--" if x is None or x is pd.NA else esc(x)
    return "\n".join([r"\begin{tabular}{" + "l" * df.shape[1] + "}", r"\hline", " & ".join(map(esc, df.columns)) + r" \\", r"\hline",
                      *(" & ".join(map(c, r)) + r" \\" for r in df.itertuples(index=False)), r"\hline", r"\end{tabular}", ""])

def leer_corrida(d, oficial, manifiesto="run_manifest.json", claves=()):
    """Manifiesto de una corrida. Una carpeta sin él no es una corrida (p. ej. si falló la escritura): se rechaza, igual que si una salida declarada falta o cambió.
    claves: archivos que deben figurar en el manifiesto."""
    r = comprobar_lectura(d, oficial); f = f"{r}/{A4.nombre(manifiesto, not oficial)}"
    if not os.path.isfile(f): raise Rechazo(f"{d}: sin {os.path.basename(f)}, no es una corrida válida")
    try: M = json.load(open(f)); H = dict(M["salidas_sha256"])
    except Exception as ex: raise Rechazo(f"{d}: {os.path.basename(f)} ilegible o sin salidas_sha256: {ex}")
    if bool(M.get("modo_prueba")) == oficial: raise Rechazo(f"{d}: corrida de otro modo (prueba u oficial)")
    mal = sorted(set(claves) - set(H)) + sorted(k for k, h in H.items() if not os.path.isfile(f"{r}/{k}") or sha_archivo(f"{r}/{k}") != h)
    if mal or not H: raise Rechazo(f"{d}: corrida incompleta o alterada: {mal or 'sin salidas'}")
    return M

def agregar_claims(filas, oficial):
    if not oficial: raise Rechazo("modo prueba: no se toca outputs/claims.jsonl")
    with open(f"{ROOT}/outputs/claims.jsonl", "a") as fh: fh.writelines(json.dumps(limpio(x), ensure_ascii=False) + "\n" for x in filas)

# ---------- lectura con marca y hash
class Lector:
    def __init__(s, oficial): s.oficial, s.hashes, s.rutas = oficial, {}, {}
    def __call__(s, clave, p):
        r = comprobar_lectura(p, s.oficial)
        if not os.path.isfile(r): raise Rechazo(f"{clave}: falta el archivo {p}")
        s.hashes[clave], s.rutas[clave] = sha_archivo(r), os.path.relpath(r, os.path.realpath(ROOT))
        try: o = pd.read_parquet(r) if r.endswith(".parquet") else pd.read_csv(r, dtype={"isco2": str, "isco08": str}) if r.endswith(".csv") else pd.read_json(r, lines=True) if r.endswith(".jsonl.gz") else json.load(open(r))
        except Exception as ex: raise Rechazo(f"{clave}: ilegible: {ex}")
        comprobar_marca(clave, o, r, s.oficial); return o.drop(columns=MARCA) if isinstance(o, pd.DataFrame) and MARCA in o else o

def comprobar_marca(clave, o, ruta, oficial):
    en = MARCA in o and bool(np.all(o[MARCA]))
    if oficial and (MARCA in o or "PRUEBA" in os.path.basename(ruta) or (isinstance(o, dict) and o.get("modo_prueba"))): raise Rechazo(f"{clave}: entrada de prueba en modo oficial")
    if not oficial and not en: raise Rechazo(f"{clave}: entrada sin la marca {MARCA}")

def comprobar_puerta(gate, hashes, sha_prereg):
    """gate = {'prereg': sha, 'entradas': {clave: sha}}. Cualquier diferencia rechaza, sin calcular nada."""
    if sha_prereg != SHA_PREREG or gate.get("prereg") != sha_prereg: raise Rechazo("GATE: el SHA-256 del preregistro no coincide")
    E = gate.get("entradas") or {}; malos = sorted(k for k in set(E) | set(hashes) if E.get(k) != hashes.get(k))
    if malos: raise Rechazo(f"GATE: hash distinto o ausente en {malos}")

def hashes_codigo(): return {f: sha_archivo(f"{ROOT}/{f}") for f in CODIGO}
def comprobar_codigo(gate, actual):
    """El código que corre debe ser el revisado. Se comprueba antes de abrir ninguna entrada."""
    G = gate.get("codigo") or {}; malos = sorted(k for k in set(G) | set(actual) if G.get(k) != actual.get(k))
    if malos: raise Rechazo(f"GATE: el código no es el revisado; hash distinto o ausente en {malos}")
def leer_puerta(ruta=GATE):
    f = _real(ruta)
    if not os.path.isfile(f): raise Rechazo(f"no existe {ruta}: se crea solo tras la revisión de Fable")
    return json.load(open(f))
def leer_texto(p): return open(_real(p)).read()

# ---------- contratos: columnas, rangos y conteos. Devuelven lista de errores; vacía = válido
COLS = {
    "consenso": {"task_id", "nivel", "share", "minutos", "n_calificadores"}, "ratings": {"task_id", "rater", "level", "share", "minutes"},
    "tareas_meta": {"task_id", "onet_soc", "tipo_actividad"}, "clases": {"task_id", "clase", "nivel", "minutos"}, "muestra": {"task_id", "clase", "en_300"},
    "enlaces": {"isco08", "soc", "onet_soc", "task_id", "w_ot", "k_enlaces", "imputado", "isco_origen"},
    "ejecuciones": {"task_id", "clase", "generador", "instancia", "config", *COSTOS, "checks", "esenciales", "accept", "hinst_min_openai", "hinst_min_gemma", "agoto_30min", "entrega_ausente", "excluida"},
    "panel": {"iso3", "grupo", "isco2", "isco1", "conjunto", *(f"{a}_{s}" for a in ("emp", "asal", "asal_falta", "horas", "w1", "w1ppa") for s in "TMF"), "inf", "formal", "origen",
              "f_tstar", "f_lbn", "f_inflacion50", "f_h2a", "f_h3c", "w1_T_horario", "w1_T_mensual"},
    "pesos4": {"isco08", "isco2", "isco1", "w_equal", "w_oes_us", "w_geih_co"}, "oews": {"isco2", "isco1", "r"}}
FLAGS = ["f_tstar", "f_lbn", "f_inflacion50", "f_h2a", "f_h3c"]

COLS_SENS = {"task_id", "nivel", "share", "minutos"}      # adi y haiku: obligatorias en oficial (ejes del §6)
PARES_P041 = ("nivel", "share", "minutos")

def normalizar(I):
    """adi: las cuatro columnas de adi_tarea. haiku: admite el archivo del ADI (una fila por llamada; las fallidas no traen nivel y se descartan)."""
    if "haiku" in I: I["haiku"] = I["haiku"].rename(columns={"level": "nivel", "share_delegable": "share", "minutes_human": "minutos"}); I["haiku"] = I["haiku"][I["haiku"].nivel.notna()].reset_index(drop=True) if "nivel" in I["haiku"] else I["haiku"]
    for k in ("adi", "haiku"):
        if k in I and COLS_SENS <= set(I[k].columns): I[k] = I[k][sorted(COLS_SENS)]
    return I

def consenso_primario(I, fallido=None):
    """Consenso que usa S0. Sin calificador fallido, la mediana de los 3. Con uno, los dos restantes (prereg §6) con la regla P04-1: nivel = mínimo; share y minutos = mediana."""
    C = I["consenso"][["task_id", "nivel", "share", "minutos"]]
    if fallido is None: return C
    if fallido not in PANEL: raise Rechazo(f"calificador desconocido: {fallido}")
    g = I["ratings"][I["ratings"].rater != fallido].groupby("task_id")
    return pd.DataFrame({"nivel": g["level"].min().astype(int), "share": g["share"].median().astype(float), "minutos": g["minutes"].median().astype(float)}).reindex(C.task_id).rename_axis("task_id").reset_index()

def validar(I, oficial, fallido=None):
    """I: dict de tablas ya leídas. Estructura en ambos modos; conteos del preregistro solo en oficial (en prueba los mundos son pequeños)."""
    E = []; falta = lambda k: sorted(COLS[k] - set(I[k].columns))
    for k in COLS:
        if k not in I: E.append(f"{k}: falta la entrada")
        elif falta(k): E.append(f"{k}: faltan columnas {falta(k)}")
    if E: return E
    C, R, X, L, P, J = I["consenso"], I["ratings"], I["tareas_meta"], I["enlaces"], I["panel"], I["ejecuciones"]; T = set(C.task_id)
    chk = lambda c, m: None if c else E.append(m)
    chk(C.task_id.is_unique, "consenso: task_id repetido"); chk((C.n_calificadores == 3).all(), "consenso: n_calificadores distinto de 3")
    chk(C.nivel.isin([0, 1, 2, 3]).all() and C.share.between(0, 100).all() and np.isfinite(C.minutos).all() and (C.minutos >= 0).all(), "consenso: valores fuera de rango")
    chk(len(R) == 3 * len(C) and set(R.rater) == set(PANEL) and not R.duplicated(["task_id", "rater"]).any() and set(R.task_id) == T and R[["level", "share", "minutes"]].notna().all().all(), "ratings: no son 3 calificadores completos por tarea")
    if not E:
        m = R.groupby("task_id")[["level", "share", "minutes"]].median().reindex(C.task_id)
        chk(np.allclose(m.to_numpy(float), C[["nivel", "share", "minutos"]].to_numpy(float)), "consenso: no es la mediana de ratings")
    P2 = C if E else consenso_primario(I, fallido); cont = "" if fallido is None else f" (sin {fallido}, la tabla de clases y la muestra deben salir del consenso de 2; 04b aún no lo admite)"
    if fallido and not E:
        cs = [f"{x}_sin_{fallido}" for x in PARES_P041]; hay = set(cs) <= set(C.columns)
        chk(hay or not oficial, f"consenso: faltan {cs}; 04a debe correrse con --regla-par min --regla-par-continuas mediana (P04-1)")
        if hay: chk(np.allclose(C[cs].to_numpy(float), P2[list(PARES_P041)].to_numpy(float)), f"consenso: el de 2 calificadores no coincide con las columnas sin_{fallido} de 04a")
    for k in ("adi", "haiku"):
        if k not in I: continue
        Z = I[k]; mal = sorted(COLS_SENS - set(Z.columns)); chk(not mal, f"{k}: faltan columnas {mal}")
        if mal: continue
        chk(Z.task_id.is_unique and (set(Z.task_id) == T if k == "adi" else set(Z.task_id) <= T and len(Z) >= .99 * len(T)), f"{k}: tareas repetidas o distintas del consenso")
        chk(Z.nivel.isin([0, 1, 2, 3]).all() and Z.share.between(0, 100).all() and np.isfinite(Z.minutos).all() and (Z.minutos >= 0).all(), f"{k}: valores fuera de rango")
    chk(X.task_id.is_unique and set(X.task_id) == T, "tareas_meta: tareas distintas del consenso"); chk(X.tipo_actividad.isin(TIPOS).all(), "tareas_meta: tipo de actividad desconocido")
    K = I["clases"]; chk(set(K.task_id) == set(P2.task_id[P2.nivel >= 2]), "clases: no son las tareas con consenso >= L2" + cont); chk(set(K.clase) <= set(CLASES), "clases: clase desconocida")
    S = I["muestra"]; chk(S.task_id.is_unique and S.set_index("task_id").clase.equals(K.set_index("task_id").clase.reindex(S.task_id)), "muestra: clase distinta de la tabla de clases")
    try:
        ct = cortes_tercil(K); chk((asignar_clase(K.nivel, K.minutos, X.set_index("task_id").tipo_actividad.reindex(K.task_id), ct) == K.clase.to_numpy()).all(), "clases: no se reproducen con nivel, minutos y tipo")
    except Rechazo as ex: E.append(f"clases: {ex}")
    chk(set(L.task_id) == T, "enlaces: tareas distintas del consenso"); chk(np.allclose(L.groupby("isco08").w_ot.sum(), 1, atol=1e-9) and (L.w_ot >= 0).all(), "enlaces: los pesos no suman 1 por ISCO-4")
    B = L[~L.imputado]; chk((B.isco08 == B.isco_origen).all() and set(L.isco_origen) <= set(B.isco08), "enlaces: isco_origen inválido")
    chk((B.groupby("soc").isco08.nunique().reindex(B.soc).to_numpy() == B.k_enlaces.to_numpy()).all(), "enlaces: k_enlaces no es el número de ISCO del SOC")
    chk(set(I["pesos4"].isco08) == set(L.isco08), "pesos4: ISCO-4 distintos de los enlaces")
    O = I["oews"]; chk(O.isco2.is_unique and set(I["pesos4"].isco2) <= set(O.isco2) and (O.r > 0).all(), "oews: falta r en algún subgrupo o hay repetidos")
    j = J[~J.excluida.astype(bool)]
    chk(not J.duplicated(["task_id", "generador", "config"]).any(), "ejecuciones: repetidas"); chk(set(J.task_id) == set(S.task_id[S.en_300]), "ejecuciones: tareas distintas de la muestra de 300")
    chk(set(J.generador) <= set(GENERADORES) and set(J.config) <= set(CONFIGS), "ejecuciones: generador o configuración desconocidos")
    chk(J.groupby("task_id").size().eq(4).all(), "ejecuciones: cada tarea debe tener 4 filas (2 instancias x 2 configuraciones)")
    chk(J.clase.to_numpy().tolist() == K.set_index("task_id").clase.reindex(J.task_id).tolist(), "ejecuciones: clase distinta de la base")
    chk(j[[c for c in COSTOS if "bruto" in c]].notna().all().all() and (j.costo_bruto_1h > 0).all(), "ejecuciones: costo faltante (debe imputarse con el mayor de su clase y configuración)")
    chk(((j.hinst_min_openai > 0) | (j.hinst_min_gemma > 0)).all(), "ejecuciones: pendientes de infraestructura (h_inst sin ninguna estimación)")
    chk("pendiente_infra" not in J or not J.pendiente_infra.any(), "ejecuciones: pendientes de infraestructura")
    chk(not (j.accept.astype(bool) & (j.agoto_30min.astype(bool) | j.entrega_ausente.astype(bool))).any(), "ejecuciones: aceptada una entrega ausente o agotada")
    chk(set(P.grupo) <= set(GRUPOS) and not P.duplicated(["iso3", "conjunto", "isco2"]).any(), "panel: grupo desconocido o filas repetidas")
    chk(P.groupby(["iso3", "conjunto"])[["grupo", "origen", *FLAGS]].nunique().le(1).all().all(), "panel: banderas que cambian dentro de un país")
    chk((P[["w1_T", "w1_M", "w1_F"]].fillna(1) > 0).all().all() and (P[["emp_T", "asal_T", "inf", "formal"]].fillna(0) >= 0).all().all(), "panel: salario no positivo o empleo negativo")
    Q = P[P.conjunto == "estricto"]; Q1 = Q.drop_duplicates("iso3"); chk(len(Q) > 0 and set(Q.isco2) <= set(O.isco2), "panel: sin países estrictos o subgrupo sin r")
    chk((Q.groupby("iso3")[["asal_T", "asal_M", "asal_F"]].sum() > 0).all().all(), "panel: países estrictos sin asalariados a 2 dígitos; falta una regla de autor principal (PN-3): " + ", ".join(_sin_asalariados(Q)))
    chk(Q[Q.f_h2a][["inf", "formal"]].notna().all().all(), "panel: país de H2a sin informalidad")
    fa = [P[f"asal_falta_{s}"] for s in "TMF"]; chk(all(pd.api.types.is_bool_dtype(x) for x in fa) and not any((x & (P[f"asal_{s}"].fillna(0) > 0)).any() for x, s in zip(fa, "TMF")), "panel: asal_falta_* no es lógica o marca celdas con asalariados")
    if oficial:
        chk(j[[c for c in COSTOS if "neto" in c]].notna().all().all(), "ejecuciones: falta el costo neto (04e --costo-fijo, G2-8)")
        chk(len(C) == N_TAREAS, f"consenso: {len(C)} tareas, se esperaban {N_TAREAS}"); chk(int(S.en_300.sum()) == N_MUESTRA and len(S) == 1200, "muestra: no son 300 dentro de 1.200")
        chk(len(J) == 1200, f"ejecuciones: {len(J)} filas, se esperaban 1.200"); chk(set(S.clase) == set(CLASES), "muestra: no están las 14 clases")
        chk(Q1.grupo.value_counts().to_dict() == PARTICION, f"panel: partición {Q1.grupo.value_counts().to_dict()}, se esperaba {PARTICION}")
        chk(Q1[Q1.f_h2a].grupo.value_counts().to_dict() == PARTICION_H2A, f"panel: los países de H2a no son {N_H2A} {PARTICION_H2A}")
        chk(int(Q1.f_h3c.sum()) == N_H3C, f"panel: los países de H3c no son {N_H3C}"); chk(int((Q1.origen == "horario").sum()) == N_HORARIO, f"panel: los países de origen horario no son {N_HORARIO}")
    return E

def registro_exclusiones(P, oficial):
    """Lo que va al manifiesto: países excluidos, motivo, decisión y tamaño de cada muestra antes y después. En oficial, el país debe estar y con el año y origen para los que se decidió: con otro dato la regla no vale."""
    for c, x in EXCLUSIONES.items():
        q = P[P.iso3 == c]; mal = not len(q) or set(q.origen) != {x["origen"]} or set(q["anio_ingreso"] if "anio_ingreso" in q else [None]) != {x["anio_ingreso"]}
        if oficial and mal: raise Rechazo(f"exclusión de {c}: el panel no lo trae con ingreso {x['origen']} de {x['anio_ingreso']}; la regla del 21 dic 2026 no se puede aplicar sin revisarla")
    Q = P[P.conjunto == "estricto"].drop_duplicates("iso3"); f = lambda z: {"estrictos": len(z), **{g: int((z.grupo == g).sum()) for g in GRUPOS}, "h2a": int(z.f_h2a.sum()), "h3c": int(z.f_h3c.sum()), "horario": int((z.origen == "horario").sum())}
    return {"paises": {c: x | {"en_el_panel": bool((P.iso3 == c).any())} for c, x in EXCLUSIONES.items()}, "alcance": "S0 y todas las especificaciones y sensibilidades, también todos los ejes de países; excepción: robustness_madagascar.csv",
            "muestra_validada": f(Q), "muestra_analizada": f(Q[~Q.iso3.isin(list(EXCLUSIONES))])}

def _sin_asalariados(Q): s = (Q.groupby("iso3")[["asal_T", "asal_M", "asal_F"]].sum() > 0).all(axis=1); return list(s.index[~s])

def cortes_tercil(K):
    """Cortes base (03b): terciles de minutos entre las elegibles, fijos en todas las extracciones."""
    if not len(K): raise Rechazo("sin tareas elegibles")
    return tuple(K.minutos.quantile([1 / 3, 2 / 3]))
def codigo_clase(nivel, minutos, tipo, cortes):
    """Índice 0-13 en CLASES; -1 si nivel < 2. tipo: índice en TIPOS."""
    nivel, m = np.asarray(nivel), np.asarray(minutos, float); t = np.where(m <= cortes[0], 0, np.where(m <= cortes[1], 1, 2))
    return np.where(nivel == 2, t * 4 + np.asarray(tipo), np.where(nivel == 3, np.where(t == 0, 12, 13), -1))
def asignar_clase(nivel, minutos, tipo, cortes):
    return np.array(CLASES + (None,), dtype=object)[codigo_clase(nivel, minutos, pd.Index(TIPOS).get_indexer(pd.Index(tipo)), cortes)]

def validar_acuerdo(agr, dec, fallido=None):
    """Test-retest (prereg §6). Un fallo ya evaluado (brecha >= 7 días y kappa < 0,80) obliga a declarar --calificador-fallido, y lo declarado debe constar como fallo: el código no marca a nadie.
    PA-2 = esperar: además, los tres calificadores deben estar evaluados."""
    T = agr[agr.estadistico == "kappa_w_test_retest"].set_index("panel"); es = lambda x, v: str(x).lower() == v
    ev = {r: r in T.index and es(T.brecha_ok_7d[r], "true") and (es(T.cumple[r], "true") or es(T.cumple[r], "false")) for r in PANEL}; mal = [r for r in PANEL if ev[r] and es(T.cumple[r], "false")]
    if len(mal) > 1: return [f"acuerdo: fallan el test-retest {mal}; con un solo calificador no hay regla de consenso (PENDIENTE, autor principal)"]
    E = [f"acuerdo: test-retest de {r} no superado: el prereg §6 lo pasa a sensibilidad; declare --calificador-fallido {r}" for r in mal if r != fallido]
    if fallido and fallido not in mal: E.append(f"acuerdo: --calificador-fallido {fallido}, pero agreement.csv no registra un test-retest evaluado y no superado")
    return E + ([f"acuerdo: test-retest de {r} " + ("ausente" if r not in T.index else "no evaluado") for r in PANEL if not ev[r]] if dec["pa2"] == "esperar" else [])

def validar_informes(I, h, dec, codigo, decisiones_md):
    """Oficial: los informes de 04c, 04d y 04e describen estas mismas entradas y salieron del código revisado."""
    E, c, d, e = [], I["inf04c"], I["inf04d"], I["inf04e"]
    for n, x, s, ks in (("04c", c, "scripts/04c_pairs_links.py", {"enlaces": "pairs_links.parquet", "tareas_meta": "tasks_meta.parquet"}), ("04d", d, "scripts/04d_country_panel.py", {"panel": "country_panel.parquet"}), ("04e", e, "scripts/04e_agent_runs_table.py", {"ejecuciones": "agent_runs.parquet"})):
        E += [f"informe {n}: el hash de {k} no coincide" for k, f in ks.items() if not h.get(k) or (x.get("salidas_sha256") or {}).get(f) != h[k]]
        if x.get("sha256_script") != codigo.get(s): E.append(f"informe {n}: lo produjo otra versión del script")
    if c.get("base") != dec["pn1"]: E.append("informe 04c: equivalencia distinta de pn1")
    v = (d.get("argumentos") or {}).get("anio_asalariados")
    if v not in PN3 or not registrada("PN-3", "pn3", v, decisiones_md): E.append(f"informe 04d: PN-3 (pn3={v}) sin registrar en docs/decisions.md")
    if e.get("sha256_precios") != h.get("precios"): E.append("informe 04e: los precios no son los de price_table.csv")
    if e.get("sha256_muestra") != h.get("muestra"): E.append("informe 04e: no se hizo con esta muestra")
    if e.get("pendientes") != 0: E.append("informe 04e: hay pendientes de infraestructura")
    if e.get("neto_disponible") is not True: E.append("informe 04e: falta el costo fijo del andamiaje (G2-8)")
    if e.get("ejecuciones_tramo_100k_prompt_medio_mayor") != 0: E.append("informe 04e: prompts de más de 100 mil tokens valorados con el tramo <= 100 mil: PENDIENTE (autor principal)")
    return E

def validar_nivel_b(C, decisiones_md):
    """Prereg §4: las condiciones (1)-(4) de cada país constan en decisions.md, en una línea con 'nivel_b=PAIS condiciones=1,2,3,4'."""
    return [f"nivel_b {p}: condiciones (1)-(4) sin registrar en docs/decisions.md ('nivel_b={p} condiciones=1,2,3,4')" for p in sorted(set(C.pais))
            if not any(re.search(rf"\bnivel_b={re.escape(p)}\b", l) and re.search(r"\bcondiciones=1,2,3,4(?![\d,])", l) for l in decisiones_md.splitlines())]

def validar_manifiestos(man4a, man4b, h, dec_pend=("P04-1", "P04-2", "P04-3", "P04-4", "P04-5", "P04-6", "P04-7"), decisiones_md="", codigo=None):
    """Oficial: hash de consenso/ratings/acuerdo = manifiesto de 04a; muestra y clases = manifiesto de 04b; comprobaciones de 04b; P04 resueltas en decisions.md."""
    E = []; s4a, s4b = man4a.get("salidas_sha256", {}), man4b.get("salidas_sha256", {})
    for k, f in (("consenso", "consensus_3raters.parquet"), ("ratings", "ratings_long.parquet"), ("acuerdo", "agreement.csv")):
        if s4a.get(f) != h.get(k): E.append(f"{k}: hash distinto del manifiesto de 04a")
    for k, f in (("muestra", "agent_sample_newconsensus.csv"), ("clases", "agent_task_classes_newconsensus.parquet")):
        if s4b.get(f) != h.get(k): E.append(f"{k}: hash distinto del manifiesto de 04b")
    if (man4b.get("entradas_sha256") or {}).get("consenso") != h.get("consenso"): E.append("muestra: no se hizo con este consenso")
    c = man4b.get("comprobaciones") or {}
    if not c or not all(c.values()): E.append("muestra: comprobaciones de 04b incompletas o fallidas")
    if man4a.get("modo_prueba") or man4b.get("modo_prueba"): E.append("manifiesto de prueba")
    if codigo is not None:      # N5: la muestra salió de las versiones revisadas de 04b y 03b
        E += [f"muestra: la produjo otra versión de {f}" for k, f in (("script_04b", "scripts/04b_agent_sample_new_consensus.py"), ("script_03b", "scripts/03b_agent_sample.py")) if not codigo.get(f) or (man4b.get("entradas_sha256") or {}).get(k) != codigo[f]]
    return E + [f"{p} sin decisión en docs/decisions.md" for p in dec_pend if not re.search(rf"\*\*{p}\b", decisiones_md)]

ENTRADAS = {"consenso": "consensus_3raters.parquet", "ratings": "ratings_long.parquet", "acuerdo": "agreement.csv", "man04a": "run_manifest.json", "man04b": "run_manifest_04b.json",
            "muestra": "agent_sample_newconsensus.csv", "clases": "agent_task_classes_newconsensus.parquet", "tareas_meta": "tasks_meta.parquet", "enlaces": "pairs_links.parquet",
            "ejecuciones": "agent_runs.parquet", "panel": "country_panel.parquet", "pesos4": "isco4_weights.parquet", "oews": "oews_relative_wages.parquet", "precios": "price_table.csv",
            "adi": "adi_consensus.parquet", "haiku": "adi_haiku.parquet", "inf04c": "pairs_links_report.json", "inf04d": "country_panel_report.json", "inf04e": "agent_runs_report.json"}   # nombres estándar; en oficial: adi_tarea.csv y ratings_haiku.jsonl.gz del ADI v2026.1
OPCIONALES = {"nivel_b": "level_b_cells.parquet"}

CORRIDAS = {"run_manifest.json": ("consenso", "ratings", "acuerdo"), "run_manifest_04b.json": ("muestra", "clases")}
def comprobar_corridas(rutas):
    """Oficial: consenso y muestra se leen de corridas terminadas, cada una con su manifiesto en la misma carpeta."""
    for m, ks in CORRIDAS.items():
        for d in sorted({os.path.dirname(rutas[k]) or "." for k in ks}): leer_corrida(d, True, m, [os.path.basename(rutas[k]) for k in ks if (os.path.dirname(rutas[k]) or ".") == d])

def filtrar_base(I, pn1, oficial):
    """PN-1: equivalencia SOC-ISCO de la r de OEWS y de los enlaces. En oficial las dos tablas deben traer la columna base."""
    for k in ("oews", "enlaces"):
        if oficial and "base" not in I[k]: raise Rechazo(f"{k}: falta la columna base (PN-1)")
    if "base" in I["oews"]:
        if pn1 not in set(I["oews"].base): raise Rechazo(f"oews: sin filas con base={pn1} (PN-1)")
        I["oews"] = I["oews"][I["oews"].base == pn1].reset_index(drop=True)
    if "base" in I["enlaces"] and set(I["enlaces"].base) != {pn1}: raise Rechazo(f"enlaces: equivalencia {set(I['enlaces'].base)} distinta de pn1={pn1}")
    return I

def cargar(rutas, oficial, dec, fallido=None):
    """rutas: clave -> archivo. Devuelve (tablas, lector, errores). En oficial comprueba GATE antes de validar contenidos."""
    L = Lector(oficial); comprobar_decisiones(dec, bool(rutas.get("nivel_b")))
    if oficial: gate, cod = leer_puerta(), hashes_codigo(); comprobar_codigo(gate, cod)      # sin puerta, o con otro código, no se abre ninguna entrada
    faltan = sorted(set(ENTRADAS) - {k for k, v in rutas.items() if v}) if oficial else sorted(set(COLS) - set(rutas))
    if faltan: raise Rechazo(f"entradas sin ruta: {faltan}")
    if oficial: decisiones_fechadas(dec, leer_texto("docs/decisions.md")); comprobar_corridas(rutas)
    I = normalizar({k: L(k, v) for k, v in rutas.items() if v})
    if oficial: comprobar_puerta(gate, L.hashes, sha_archivo(_real(PREREG)))
    I = filtrar_base(I, dec["pn1"], oficial)
    if dec["pn6"] == "respaldo_1_digito" and not {f"horas1_{s}" for s in "TMF"} <= set(I["panel"].columns): raise Rechazo("panel: pn6=respaldo_1_digito exige las columnas horas1_* de 04d")
    E = validar(I, oficial, fallido)
    if oficial and not E:
        md = leer_texto("docs/decisions.md"); E = validar_manifiestos(I["man04a"], I["man04b"], L.hashes, decisiones_md=md, codigo=cod) + validar_acuerdo(I["acuerdo"], dec, fallido) + validar_informes(I, L.hashes, dec, cod, md)
        if "nivel_b" in I: E += validar_nivel_b(I["nivel_b"], md)
    return I, L, E

def ahora(): return datetime.datetime.now().isoformat(timespec="seconds")
VERSIONES = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
