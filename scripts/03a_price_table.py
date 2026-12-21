"""Fase 03, tarea 1. Tabla de precios de lista (US$ por millón de tokens) leída de las instantáneas oficiales.
Uso: .venv/bin/python -I scripts/03a_price_table.py
Entradas: data/raw/prices/price_<prov>_2026-12-14.html (instantánea 1, manifiesto) y data/interim/prices_recheck/price_<prov>_recheck.html
          (segunda lectura con curl, misma fecha local; hora UTC en FETCHED_AT_UTC.txt). IDs de Anthropic: models/overview (recheck).
Salida: data/processed/price_table.csv y outputs/tables/price_table.csv (copia versionable).
Regla: un precio entra solo si se lee en la instantánea; la columna segunda_lectura dice si la relectura dio lo mismo. Nada se escribe a mano.
Los precios son datos del estudio (valoración de c_t, D15), no gasto: el proyecto no llama APIs de pago.
"""
import hashlib, html, re, os
import pandas as pd
RAW, RC = "data/raw/prices", "data/interim/prices_recheck"
URL = {"anthropic": "https://platform.claude.com/docs/en/about-claude/pricing", "openai": "https://platform.openai.com/docs/pricing",
       "gemini": "https://ai.google.dev/gemini-api/docs/pricing", "deepseek": "https://api-docs.deepseek.com/quick_start/pricing"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rd = lambda p: open(p, encoding="utf-8", errors="ignore").read()
clean = lambda x: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<script.*?</script>|<style.*?</style>", " ", x, flags=re.S)))).strip()
num = lambda s: float(re.search(r"\$([0-9]*\.?[0-9]+)", s).group(1)) if s and re.search(r"\$([0-9]*\.?[0-9]+)", s) else None

def tables(t):
    out = []
    for tb in re.findall(r"<table.*?</table>", t, flags=re.S):
        out.append([[clean(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, flags=re.S)] for tr in re.findall(r"<tr.*?</tr>", tb, flags=re.S)])
    return out

def anthropic(t, ids):
    T, R = tables(t), []
    def rows(tab, modo):
        prev = None
        for r in tab[2:]:
            if len(r) < 2 or not r[1].startswith("$"):
                continue
            if r[0].startswith("$"):   # fila de continuación: tramo de prompt largo de Haiku 5.5
                name, cells, tramo = prev, r, "prompt>100k"
            else:
                name = re.match(r"(Claude [A-Za-z]+ [0-9.]+)", r[0]).group(1); prev = name; cells, tramo = r[1:], ("prompt<=100k" if "up to 100,000" in r[1] else "base")
            d = dict(proveedor="Anthropic", modelo=name, modalidad=modo, tramo=tramo, entrada=num(cells[0]), salida=num(cells[1]))
            if modo == "standard":
                d.update(cache_escritura_corta=num(cells[2]), cache_escritura_larga=num(cells[3]), cache_lectura=num(cells[4]), nota="caché: escritura 5 min / 1 h; lectura = hits and refreshes")
            k = name.lower().replace("claude ", "claude-").replace(" ", "-").replace(".", "-")
            d["api_id"] = k if k in ids else ""
            R.append(d)
    std = next(x for x in T if x and x[0][:3] == ["Model", "Base tokens", "Prompt caching"]); rows(std, "standard")
    bat = next(x for x in T if x and x[0][:2] == ["Model", "Batch tokens"]); rows(bat, "batch")
    fast = next(x for x in T if x and x[0] == ["Model", "Input", "Output"])
    for r in fast[1:]:
        name = r[0]; k = name.lower().replace("claude ", "claude-").replace(" ", "-").replace(".", "-")
        R.append(dict(proveedor="Anthropic", modelo=name, api_id=k if k in ids else "", modalidad="fast", tramo="base", entrada=num(r[1]), salida=num(r[2]), nota="fast mode; multiplicadores de caché se aplican encima"))
    return R

def openai(t):
    T, pos = tables(t), [m.start() for m in re.finditer(r"<table", t)]
    R = []
    for i, tab in enumerate(T):
        if not (len(tab) > 1 and tab[1][:4] == ["Model", "Input", "Output", "Cached input"]): continue
        ctx = clean(t[max(0, pos[i] - 6000):pos[i]])[-400:]
        # el título de la pestaña es la última palabra clave antes de la tabla (orden observado: Standard, Fast, Ultrafast, Batch)
        modo = max(((ctx.rfind(k), k) for k in ("Standard", "Fast", "Ultrafast", "Batch")), key=lambda z: z[0])[1].lower()
        for r in tab[2:]:
            R.append(dict(proveedor="OpenAI", modelo=r[0], api_id=r[0], modalidad=modo, tramo="base", entrada=num(r[1]), salida=num(r[2]), cache_lectura=num(r[3]),
                          cache_escritura_corta=num(r[4]), cache_escritura_larga=num(r[5]), nota="caché: escritura 30 min / 12 h"))
    return R

GEM = ["gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-argon", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite",
       "gemini-3.1-flash-lite", "gemini-3.1-pro-preview", "gemini-3-flash-preview", "gemini-2.5-flash-lite"]
def gemini(t):
    t = clean(t); secs = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r'## ([^{]+)\{% id="([a-z0-9.\-]+)" %\}', t)]
    R = []
    for j, (p, name, idd) in enumerate(secs):
        if idd not in GEM: continue
        body = t[p:secs[j + 1][0] if j + 1 < len(secs) else len(t)]
        for modo, tb in re.findall(r'\{% tab title="([^"]+)" %\}(.*?)\{% /tab %\}', body, flags=re.S):
            if modo not in ("Standard", "Batch"): continue
            f = {}
            for k in ("Input price", "Output price", "Context caching price"):
                m = re.search(r"\* " + k + r"[^*]*\* [^*]*\* ([^-]*?)(?:---|\{% /table)", tb); f[k] = m.group(1).strip() if m else ""
            prices = {k: re.findall(r"\$([0-9]*\.?[0-9]+)(?!\s*/ 1,000,000 tokens per hour)", v) for k, v in f.items()}
            tramos = [("base", 0)]
            if "prompts > 200k" in f["Input price"]: tramos = [("prompt<=200k", 0), ("prompt>200k", 1)]
            elif "through December 31, 2026" in f["Input price"]: tramos = [("hasta 2026-12-31", 0), ("desde 2027-01-01", 1)]
            for tr, ix in tramos:
                g = lambda k: float(prices[k][ix]) if len(prices[k]) > ix else (float(prices[k][0]) if prices[k] else None)
                R.append(dict(proveedor="Google", modelo=name, api_id=idd, modalidad=modo.lower(), tramo=tr, entrada=g("Input price"), salida=g("Output price"),
                              cache_lectura=g("Context caching price"), nota=("texto/imagen/video; " if "(text" in f["Input price"] else "") + ("caché implícita" if "Implicit" in f["Context caching price"] else "almacenamiento de caché por hora aparte")))
    return R

def deepseek(t):
    t = clean(t); R = []
    m = re.search(r"MODEL (\S+) \(1\) (\S+) BASE URL", t); ids = [m.group(1), m.group(2)]
    v = re.search(r"MODEL VERSION (\S+) (\S+) THINKING", t); vers = [v.group(1), v.group(2)]
    for franja in ("OFF-PEAK", "PEAK"):
        hit = re.search(r"CACHE HIT\) OFF-PEAK \$(\S+) \$(\S+) PEAK \$(\S+) \$(\S+)", t).groups()
        miss = re.search(r"CACHE MISS\) OFF-PEAK \$(\S+) \$(\S+) PEAK \$(\S+) \$(\S+)", t).groups()
        out = re.search(r"OUTPUT TOKENS OFF-PEAK \$(\S+) \$(\S+) PEAK \$(\S+) \$(\S+)", t).groups()
        o = 0 if franja == "OFF-PEAK" else 2
        for k in (0, 1):
            R.append(dict(proveedor="DeepSeek", modelo=vers[k], api_id=ids[k], modalidad="standard", tramo=franja.lower(), entrada=float(miss[o + k]), salida=float(out[o + k]),
                          cache_lectura=float(hit[o + k]), nota="pico: 01-04 y 06-10 UTC lun-vie; valle = el resto"))
    return R

def leer(prov, path):
    t = rd(path)
    if prov == "anthropic":
        ov = f"{RC}/anthropic_models_overview.html"
        ids = set(re.findall(r"claude-(?:fable|opus|sonnet|haiku|mythos)-[0-9][-0-9a-z]*", rd(ov))) if os.path.exists(ov) else set()
        return anthropic(t, ids)
    return {"openai": openai, "gemini": gemini, "deepseek": deepseek}[prov](t)

K = ["proveedor", "modelo", "modalidad", "tramo"]; P = ["entrada", "salida", "cache_lectura", "cache_escritura_corta", "cache_escritura_larga"]
fecha_rc = open(f"{RC}/FETCHED_AT_UTC.txt").read().strip() if os.path.exists(f"{RC}/FETCHED_AT_UTC.txt") else ""
out = []
for prov in URL:
    a = pd.DataFrame(leer(prov, f"{RAW}/price_{prov}_2026-12-14.html"))
    rc = f"{RC}/price_{prov}_recheck.html"
    b = pd.DataFrame(leer(prov, rc)) if os.path.exists(rc) else pd.DataFrame(columns=K + P)
    for c in P:
        for d in (a, b):
            if c not in d: d[c] = None
    m = a.merge(b[K + P], on=K, how="left", suffixes=("", "_rc"), indicator=True)
    m["segunda_lectura"] = ["coincide" if r._merge == "both" and all((pd.isna(r[c]) and pd.isna(r[c + "_rc"])) or r[c] == r[c + "_rc"] for c in P) else ("difiere" if r._merge == "both" else "sin_relectura") for _, r in m.iterrows()]
    m["url"], m["fecha_consulta"], m["fecha_relectura_utc"] = URL[prov], "2026-12-14", fecha_rc
    m["sha256_instantanea"] = sha(f"{RAW}/price_{prov}_2026-12-14.html"); m["sha256_relectura"] = sha(rc) if os.path.exists(rc) else ""
    out.append(m.drop(columns=[c + "_rc" for c in P] + ["_merge"]))
T = pd.concat(out, ignore_index=True)

# --- Complemento G2 (15 dic 2026): filas que faltaban según el traspaso 05 de Fable. Todo se lee de instantáneas fechadas. ---
G2 = "data/interim/prices_g2"
if os.path.exists(f"{G2}/price_openai_devdocs_2026-12-15.md"):
    # (a) OpenAI, tramo > 272 mil tokens de entrada. La tabla larga se carga en el cliente y no está en el HTML del 14 dic; la versión markdown de la
    # página (platform.openai.com/docs/pricing redirige a developers.openai.com/api/docs/pricing) trae ambas columnas. Relectura = segunda descarga con Accept: text/markdown.
    def oai_long(path):
        R, modo = [], None
        for ln in open(path, encoding="utf-8"):
            h = re.match(r"#{3,4} (Standard|Fast|Ultrafast|Batch|Flex)\b", ln)
            if h: modo = h.group(1).lower(); continue
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if modo and len(c) == 11 and c[0] not in ("Model", "---") and c[6].startswith("$"):
                R.append(dict(proveedor="OpenAI", modelo=c[0], api_id=c[0], modalidad=modo, tramo="prompt>272k", entrada=num(c[6]), salida=num(c[7]), cache_lectura=num(c[8]),
                              cache_escritura_corta=num(c[9]), cache_escritura_larga=num(c[10]), nota="contexto largo (> 272K tokens de entrada); caché: escritura 30 min / 12 h",
                              corto_e=num(c[1]), corto_s=num(c[2]), corto_c=num(c[3])))
        return pd.DataFrame(R).drop_duplicates(["modelo", "modalidad"])
    a = oai_long(f"{G2}/price_openai_devdocs_2026-12-15.md"); b = oai_long(f"{G2}/price_openai_devdocs_2026-12-15_relectura.md")
    a = a[a.modelo.isin(T[T.proveedor == "OpenAI"].modelo)]   # solo modelos ya presentes en la tabla corta
    chk = a.merge(T[(T.proveedor == "OpenAI") & (T.tramo == "base")][["modelo", "modalidad", "entrada", "salida", "cache_lectura"]], on=["modelo", "modalidad"], suffixes=("", "_t"))
    assert ((chk.corto_e == chk.entrada_t) & (chk.corto_s == chk.salida_t) & (chk.corto_c == chk.cache_lectura_t)).all(), "la tabla corta del markdown no coincide con la del 14 dic"
    m = a.merge(b[K + P], on=K, how="left", suffixes=("", "_rc"), indicator=True)
    m["segunda_lectura"] = ["coincide" if r._merge == "both" and all(r[c] == r[c + "_rc"] or (pd.isna(r[c]) and pd.isna(r[c + "_rc"])) for c in P) else "difiere" for _, r in m.iterrows()]
    m = m.drop(columns=[c + "_rc" for c in P] + ["_merge", "corto_e", "corto_s", "corto_c"])
    m["url"], m["fecha_consulta"] = "https://developers.openai.com/api/docs/pricing", "2026-12-15"
    m["sha256_instantanea"] = sha(f"{G2}/price_openai_devdocs_2026-12-15.md"); m["sha256_relectura"] = sha(f"{G2}/price_openai_devdocs_2026-12-15_relectura.md")
    m["fecha_relectura_utc"] = open(f"{G2}/FETCHED_AT_UTC.txt").read().strip()
    # (b) Gemini 4: desde el 12 ene 2027 la escritura de caché cuesta 1,25 × la entrada base del nivel y la lectura 0,05 × (aviso en la instantánea del 14 dic).
    g = clean(rd(f"{RAW}/price_gemini_2026-12-14.html"))
    assert "Starting January 12, 2027, cache writes on all Gemini 4 models cost 1.25x your service tier's base input rate" in g and "(0.05x)" in g
    gm = T[(T.proveedor == "Google") & T.api_id.str.startswith("gemini-4-")].copy()
    gm["tramo"] = "desde 2027-01-12"; gm["cache_escritura_corta"] = 1.25 * gm.entrada; gm["cache_lectura"] = 0.05 * gm.entrada
    gm["nota"] = "regla de la página: escritura de caché = 1,25 × entrada base; lectura = 0,05 × (TTL mínimo 5 min); calculado, no tabulado"
    # (c) Gemini 4 Argon: obsoleto; desde el 15 dic 2026 las solicitudes se enrutan a Carbon y se facturan a precio de Carbon.
    assert "API requests to `gemini-4-argon` will automatically route to [Gemini 4 Carbon" in g
    T = pd.concat([T, m, gm], ignore_index=True)
    T.loc[T.api_id == "gemini-4-argon", "nota"] = T.loc[T.api_id == "gemini-4-argon", "nota"] + "; obsoleto: desde 2026-12-15 se enruta a gemini-4-carbon con precios de Carbon"
T = T[["proveedor", "modelo", "api_id", "modalidad", "tramo"] + P + ["nota", "url", "fecha_consulta", "sha256_instantanea", "segunda_lectura", "fecha_relectura_utc", "sha256_relectura"]]
T.to_csv("data/processed/price_table.csv", index=False); os.makedirs("outputs/tables", exist_ok=True); T.to_csv("outputs/tables/price_table.csv", index=False)
print(T.groupby(["proveedor", "modalidad"]).size().to_string()); print(T.segunda_lectura.value_counts().to_string())
