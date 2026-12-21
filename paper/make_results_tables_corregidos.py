"""Build the LaTeX tables of Sections 6 and Appendices A, B and E of paper/main.tex.

Reads only (never writes) the official Level A outputs with corrected wages in
outputs/analysis/nivel_a_salarios_corregidos (Madagascar excluded),
the strict country panel and docs/deviations.md; writes paper/tables/*.tex.
Usage: .venv/bin/python paper/make_results_tables_corregidos.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NA = ROOT / "outputs/analysis/nivel_a_salarios_corregidos"
OUT = ROOT / "paper/tables"
OUT.mkdir(exist_ok=True)

GROUPS = [
    ("bajo", "Low income (6)"),
    ("medio_bajo", "Lower-middle (17)"),
    ("medio_alto", "Upper-middle (27)"),
    ("alto", "High income (37)"),
    ("bajo+medio_bajo", "Low + lower-middle (23)"),
    ("medio_alto+alto", "Upper-middle + high (64)"),
]


def f(x: float, d: int = 3) -> str:
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$") if s.startswith("-") else s


def ci(lo: float, hi: float, d: int = 3) -> str:
    return f"[{f(lo, d)}, {f(hi, d)}]"


def write(name: str, body: str) -> None:
    (OUT / name).write_text(body, encoding="utf-8")
    print("wrote", OUT / name)


# ---------------------------------------------------------------- Table 4
def table4() -> None:
    g = pd.read_csv(NA / "R_E_M_by_group.csv")
    rows = []
    for key, lab in GROUPS:
        def get(w, m):
            r = g[(g.salario == w) & (g.grupo == key) & (g.medida == m)].iloc[0]
            return r.estimacion, r.ic_lo, r.ic_hi
        cells = []
        for m in ["D", "R", "E", "M"]:
            e, lo, hi = get("W0", m)
            cells.append(f"{f(e)} \\newline {{\\scriptsize {ci(lo, hi)}}}")
        for m in ["R", "M"]:
            e, lo, hi = get("W2", m)
            cells.append(f"{f(e)} \\newline {{\\scriptsize {ci(lo, hi)}}}")
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\ \addlinespace")
    body = (
        "\\begin{tabular}{@{}L{3.3cm}*{6}{L{1.72cm}}@{}}\n\\toprule\n"
        " & \\multicolumn{4}{c}{W0 (primary)} & \\multicolumn{2}{c@{}}{W2}\\\\\n"
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-7}\n"
        "Income group (countries) & $D$ & $R$ & $E$ & $M$ & $R$ & $M$\\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tab4_REM_by_group.tex", body)


# ---------------------------------------------------------------- Table 5
VERD = {"apoyada": "Supported", "refutada": "Refuted", "indeterminada": "Indeterminate"}
DIR = {"H1a": "$<0.5$", "H1b": "$>0$", "H2a": "$<0$", "H3a": "$>0$", "H3b": "$>0$", "H3c": "$<0$"}


def table5() -> None:
    t = pd.read_csv(NA / "tests_family.csv")
    rows = []
    for r in t.itertuples():
        lab = r.hipotesis + (" (repl.)" if isinstance(r.rotulo, str) and r.rotulo.startswith("replic") else "")
        verdict = VERD[r.veredicto]
        verdict += r"$^{\dagger}$" if r.lenguaje_confirmatorio else ""
        rows.append(
            f"{lab} & {DIR[r.hipotesis]} & {f(r.estimacion)} & {ci(r.ic_lo, r.ic_hi)} & "
            f"{f(r.p)} & {f(r.p_holm)} & {f(r.estimacion_W2)} & {ci(r.ic_lo_W2, r.ic_hi_W2)} & "
            f"{'yes' if r.signo_W0 == r.signo_W2 else 'no'} & {verdict}\\\\"
        )
    body = (
        "\\begin{tabular}{@{}lccccccccl@{}}\n\\toprule\n"
        " & & \\multicolumn{4}{c}{W0 (primary)} & \\multicolumn{2}{c}{W2} & & \\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
        "Hypothesis & \\shortstack{Declared\\\\direction} & Estimate & 95\\% CI & $p$ & \\shortstack{$p$\\\\(Holm)} & Estimate & 95\\% CI & \\shortstack{Same\\\\sign} & Outcome\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tab5_tests.tex", body)


# ---------------------------------------------------------------- Table 6 (kappa*)
def table6() -> None:
    k = pd.read_csv(NA / "kappa_star.csv")
    k = k[(k.salario == "W0") & (k.nivel == "grupo_mediana")]
    rows = []
    for key, lab in GROUPS:
        cells = []
        for q in (0.25, 0.5, 0.75):
            r = k[(k.unidad == key) & (k.q == q)].iloc[0]
            cells.append(f"{f(r.kappa_estrella, 2)} {{\\scriptsize {ci(r.ic_lo, r.ic_hi, 2)}}}")
        rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
    body = (
        "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
        "Income group (countries) & $q = 0.25$ & $q = 0.5$ & $q = 0.75$\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tab6_kappa_star.tex", body)


# ---------------------------------------------------------------- Table 7 (sensitivities)
SENS = [
    ("robustness_salario.csv", "salario", "W2", "Wage rule W2"),
    ("robustness_salario.csv", "moneda", "PPA", "Purchasing power parity"),
    ("robustness_poblacion.csv", "poblacion", "todos los ocupados", "All employed persons"),
    ("robustness_poblacion.csv", "agregacion", "ponderada por empleo", "Employment-weighted aggregation"),
    ("robustness_calificadores.csv", "s", "uniforme 0.50", "Supervision share $s = 0.50$"),
    ("robustness_calificadores.csv", "d_t", "L3", "$d_t = \\1[\\text{level} = 3]$"),
    ("robustness_calificadores.csv", "panel", "sin_openai", "Panel without \\gpt{}"),
    ("robustness_calificadores.csv", "panel", "solo_gemma", "Open weights only (Gemma)"),
    ("robustness_calificadores.csv", "panel", "adi", "Original ADI ratings"),
    ("robustness_agentes.csv", "kappa", "v0", "Per-task cost formula (v0)"),
    ("robustness_agentes.csv", "kappa", "x3", "$\\kappa_k \\times 3$"),
    ("robustness_agentes.csv", "kappa", "x10", "$\\kappa_k \\times 10$"),
    ("robustness_agentes.csv", "config", "claude-haiku-5-5", "Haiku 5.5 only"),
    ("robustness_agentes.csv", "precio", "x0.1", "Prices $\\times 0.1$"),
    ("robustness_agentes.csv", "cache", "sin caché", "No prompt caching"),
    ("robustness_agentes.csv", "costo", "neto", "Net of scaffold fixed cost"),
    ("robustness_agentes.csv", "exito", "accept solo", "Success: judge \\texttt{accept} only"),
    ("robustness_agentes.csv", "generador", "claude-sonnet-5-5", "Instances by Sonnet 5.5 only"),
    ("robustness_agentes.csv", "generador", "gpt-6.2-sol", "Instances by \\gpt{} only"),
    ("robustness_paises.csv", "paises", "solo origen horario", "Hourly-origin countries only (65)"),
    ("robustness_paises.csv", "paises", "sin GIN, MMR, LBN", "Without Guinea, Myanmar, Lebanon (84)"),
    ("robustness_paises.csv", "paises", "98 (retroceso de año)", "Looser year rule (94)"),
]
COLS = ["H1a", "H1b", "H3c", "E[bajo+medio_bajo]", "M[bajo+medio_bajo]", "M[bajo]"]


def table7() -> None:
    s0 = pd.read_csv(NA / "robustness_salario.csv").iloc[0]
    rows = ["Main specification S0 & " + " & ".join(f(s0[c]) for c in COLS) + "\\\\", "\\midrule"]
    for fn, eje, et, lab in SENS:
        d = pd.read_csv(NA / fn)
        r = d[(d.eje == eje) & (d.etiqueta == et)]
        assert len(r) == 1, (fn, eje, et)
        r = r.iloc[0]
        rows.append(f"{lab} & " + " & ".join(f(r[c]) for c in COLS) + "\\\\")
    body = (
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        "Specification & \\shortstack{H1a: $R$\\\\low + l.-mid.} & \\shortstack{H1b\\\\gap in $R$} & \\shortstack{H3c\\\\$R^{w} - R^{m}$} & \\shortstack{$E$\\\\low + l.-mid.} & \\shortstack{$M$\\\\low + l.-mid.} & \\shortstack{$M$\\\\low}\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tab7_sensitivities.tex", body)


# ---------------------------------------------------------------- Table A.1
EXCL = {"MDG"}
GL = {"bajo": "Low", "medio_bajo": "Lower-middle", "medio_alto": "Upper-middle", "alto": "High"}


def tableA1() -> None:
    p = pd.read_parquet(ROOT / "data/interim/04d_definitivo_v3/country_panel.parquet")
    p = p[p.conjunto == "estricto"]
    s = p.groupby("iso3").agg(
        grupo=("grupo", "first"), origen=("origen", "first"), ae=("anio_empleo", "first"),
        ai=("anio_ingreso", "first"), h2a=("f_h2a", "first"), h3c=("f_h3c", "first"),
        ts=("f_tstar", "first"), inf=("f_inflacion50", "first"),
    ).reset_index()
    assert len(s) == 88
    order = {"bajo": 0, "medio_bajo": 1, "medio_alto": 2, "alto": 3}
    s = s.sort_values(["grupo", "iso3"], key=lambda c: c.map(order) if c.name == "grupo" else c)
    rows = []
    for r in s.itertuples():
        flags = ", ".join(x for x, b in (("$T^*$", r.ts), ("infl.", r.inf), ("excl.", r.iso3 in EXCL)) if b)
        rows.append(
            f"{r.iso3} & {GL[r.grupo]} & {r.ae} & {r.ai} & {'hourly' if r.origen == 'horario' else 'monthly/hours'} & "
            f"{'yes' if r.h2a else ''} & {'yes' if r.h3c else ''} & {flags}\\\\"
        )
    head = "ISO3 & Income group & Employment year & Earnings year & Earnings origin & H2a & H3c & Flags\\\\"
    body = (
        "{\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{longtable}{@{}llcclccl@{}}\n"
        "\\caption{Level A country sample (strict set, 88 countries; Madagascar excluded from all analyses)}\\label{tab:A1}\\\\\n\\toprule\n" + head + "\n\\midrule\n\\endfirsthead\n"
        "\\multicolumn{8}{@{}l}{\\itshape Table~\\ref{tab:A1} (continued)}\\\\\n\\toprule\n" + head + "\n\\midrule\n\\endhead\n"
        "\\midrule\n\\multicolumn{8}{r@{}}{\\itshape Continued on next page}\\\\\n\\endfoot\n\\bottomrule\n\\endlastfoot\n"
        + "\n".join(rows) + "\n\\end{longtable}\n}\n"
    )
    write("tabA1_countries.tex", body)
    print("A1 counts:", s.grupo.value_counts().to_dict(), "H2a", int(s.h2a.sum()), "H3c", int(s.h3c.sum()),
          "hourly", int((s.origen == "horario").sum()))


# ---------------------------------------------------------------- Table A.2
CL = {"informacion_entrada": "information input", "procesos_mentales": "mental processes",
      "produccion_trabajo": "work output", "interaccion": "interacting with others"}


def class_label(c: str) -> str:
    if c == "L3_T1":
        return "L3, T1"
    if c == "L3_T2T3":
        return "L3, T2--T3"
    lvl, t, rest = c.split("_", 2)
    return f"{lvl}, T{t[1]}, {CL[rest]}"


def tableA2() -> None:
    k = pd.read_csv(NA / "kappa_by_class.csv")
    k = k[k.generador == "ambos"]
    rows = []
    for cl, d in k.groupby("clase", sort=False):
        h = d[d.config == "claude-haiku-5-5"].iloc[0]
        so = d[d.config == "claude-sonnet-5-5"].iloc[0]
        ch = d[d.elegida]
        chosen = "none ($\\infty$)" if ch.empty else ("Haiku" if ch.iloc[0].config == "claude-haiku-5-5" else "Sonnet")
        hi = h.kappa_elegida_ic_hi
        hi_s = "$\\infty$" if hi == float("inf") else f(hi)
        rows.append(
            f"{class_label(cl)} & {int(h.n) // 2} & {f(h.tasa_exito, 2)} & {f(h.kappa)} & {f(so.tasa_exito, 2)} & {f(so.kappa)} & "
            f"{chosen} & [{f(h.kappa_elegida_ic_lo)}, {hi_s}] & {f(h.frac_extracciones_sin_config)}\\\\"
        )
    body = (
        "{\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{Haiku 5.5} & \\multicolumn{2}{c}{Sonnet 5.5} & & & \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
        "Class (level, minutes tercile, activity) & Tasks & Success & $\\kappa_{k,g}$ & Success & $\\kappa_{k,g}$ & Selected & \\shortstack{95\\% CI\\\\of $\\kappa_k$} & \\shortstack{Draws with\\\\$\\kappa_k = \\infty$}\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n}\n"
    )
    write("tabA2_kappa_by_class.tex", body)


# ---------------------------------------------------------------- Table B.2 (variance)
VEST = ["H1a", "H1b", "H2a", "H3a", "H3b", "H3c", "R[bajo]", "M[bajo]", "E[bajo+medio_bajo]"]
VLAB = {"R[bajo]": "$R$, low income", "M[bajo]": "$M$, low income", "E[bajo+medio_bajo]": "$E$, low + lower-middle"}
LAYERS = ["tareas y calificadores", "equivalencia SOC-ISCO", "κ por clase", "países", "resto no aditivo"]


def tableB2() -> None:
    v = pd.read_csv(NA / "variance_layers.csv")
    v = v[(v.salario == "W0") & (v.metodo == "una_cada_vez")]
    rows = []
    for e in VEST:
        d = v[v.estimando == e].set_index("capa")
        tot = d.loc["total", "varianza"]
        rows.append(f"{VLAB.get(e, e)} & " + " & ".join(f(d.loc[c, 'fraccion_del_total']) for c in LAYERS)
                    + " & $" + f"{tot:.2e}".replace("e-0", r"\times 10^{-") + "}$\\\\")
    body = (
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        "Estimand & \\shortstack{(1) Tasks\\\\and raters} & \\shortstack{(2)\\\\Crosswalk} & \\shortstack{(3) Agent\\\\costs} & \\shortstack{(4)\\\\Countries} & \\shortstack{Non-additive\\\\remainder} & \\shortstack{Total\\\\variance}\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tabB2_variance.tex", body)


# ---------------------------------------------------------------- Madagascar sensitivity
MCASES = [("S0: Madagascar excluido", "S0: Madagascar excluded (87)"),
          ("Madagascar incluido, salario x 1.000 (factor inferido)", "Madagascar included, wage $\\times$ 1,000 (inferred; 88)"),
          ("Madagascar incluido, salario publicado sin corregir", "Madagascar included, published wage (88)")]
MEST = ["H1a", "H1b", "H3c", "R[bajo]", "M[bajo]", "H2a", "H3a", "H3b"]


def table_madagascar() -> None:
    m = pd.read_csv(NA / "robustness_madagascar.csv")
    m = m[m.salario == "W0"]
    rows = []
    for key, lab in MCASES:
        d = m[m.caso == key].set_index("estimando")
        null = "met" if bool(d["regla_nula_cumple"].iloc[0]) else "not met"
        rows.append(f"{lab} & " + " & ".join(f(d.loc[e, 'estimacion']) for e in MEST) + f" & {null}\\\\")
    body = (
        "\\begin{tabular}{@{}L{4.0cm}ccccccccc@{}}\n\\toprule\n"
        "Case (countries) & \\shortstack{H1a: $R$\\\\low + l.-mid.} & H1b & H3c & \\shortstack{$R$\\\\low} & \\shortstack{$M$\\\\low} & H2a & H3a & H3b & \\shortstack{Null rule\\\\($M \\geq 0.9$)}\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tab8_madagascar.tex", body)


if __name__ == "__main__":
    table_madagascar()
    table4(); table5(); table6(); table7(); tableA1(); tableA2(); tableB2()
