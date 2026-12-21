"""Build Table 2 (country samples by income group) and Table 3 (rater panel, pilot
and quality gates) of paper/main.tex from existing files only.

Reads (never writes): data/processed/coverage_matrix.csv (registered plan counts),
data/interim/04d_definitivo_v3/country_panel.parquet (final panel, corrected wages),
outputs/analysis/nivel_a_salarios_corregidos/run_manifest.json (analysed sample),
outputs/pilot/rating_pilot_agreement.csv, outputs/pilot/rating_pilot_summary.json,
outputs/consensus/panel3_retests/agreement.csv and validation_report.json.
Writes paper/tables/tab2_samples.tex and paper/tables/tab3_raters.tex.
Usage: .venv/bin/python paper/make_tables_23.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/tables"
NA = ROOT / "outputs/analysis/nivel_a_salarios_corregidos"
CONS = ROOT / "outputs/consensus/panel3_retests"
GROUPS = [("bajo", "low", "Low income"), ("medio_bajo", "lower-middle", "Lower-middle"),
          ("medio_alto", "upper-middle", "Upper-middle"), ("alto", "high", "High income")]


def write(name: str, body: str) -> None:
    (OUT / name).write_text(body, encoding="utf-8")
    print("wrote", OUT / name)


def table2() -> None:
    cov = pd.read_csv(ROOT / "data/processed/coverage_matrix.csv")
    plan = cov[cov.d6_strict == True]  # noqa: E712
    p = pd.read_parquet(ROOT / "data/interim/04d_definitivo_v3/country_panel.parquet")
    p = p[p.conjunto == "estricto"].groupby("iso3").first().reset_index()
    man = json.load(open(NA / "run_manifest.json"))
    excl = set(man["exclusiones"]["paises"])
    a = p[~p.iso3.isin(excl)]
    assert len(p) == man["exclusiones"]["muestra_validada"]["estrictos"]
    assert len(a) == man["exclusiones"]["muestra_analizada"]["estrictos"]
    rows, tot = [], [0] * 8
    for g, gp, lab in GROUPS:
        pg, ag, ppl = p[p.grupo == g], a[a.grupo == g], plan[plan.ingreso_adi == gp]
        v = [len(ppl), len(pg), len(ag), int((ppl.d6_inf == True).sum()), int(ag.f_h2a.sum()),  # noqa: E712
             int(ag.f_h3c.sum()), int((ag.origen == "horario").sum()), int((ag.origen != "horario").sum())]
        tot = [x + y for x, y in zip(tot, v)]
        rows.append(f"{lab} & " + " & ".join(str(x) for x in v) + "\\\\")
    m = man["exclusiones"]["muestra_analizada"]
    assert tot[2] == m["estrictos"] and tot[4] == m["h2a"] and tot[5] == m["h3c"] and tot[6] == m["horario"]
    rows += ["\\midrule", "Total & " + " & ".join(str(x) for x in tot) + "\\\\"]
    body = (
        "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
        " & \\multicolumn{3}{c}{Level A (H1, H3a, H3b)} & \\multicolumn{2}{c}{H2a} & H3c & \\multicolumn{2}{c@{}}{Earnings origin}\\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}\\cmidrule(l){8-9}\n"
        "Income group & Plan & Panel & Analysed & Plan & Analysed & Analysed & Hourly & \\shortstack{Monthly\\\\/ hours}\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tab2_samples.tex", body)
    print("Table 2 totals", tot)


def table3() -> None:
    pil = pd.read_csv(ROOT / "outputs/pilot/rating_pilot_agreement.csv").set_index("calificador")
    pil_s = json.load(open(ROOT / "outputs/pilot/rating_pilot_summary.json"))
    ag = pd.read_csv(CONS / "agreement.csv")
    val = json.load(open(CONS / "validation_report.json"))["fuentes"]
    tr = ag[ag.estadistico == "kappa_w_test_retest"].set_index("panel")
    raters = [
        ("sonnet", "Claude Sonnet 5.5", "Anthropic", "ADI release; CLI re-test", "Panel"),
        ("openai", "\\gpt{}", "OpenAI", "Codex CLI 0.172.0", "Panel"),
        ("gemma", "Gemma 3 27B", "Google", "Ollama, open weights", "Panel"),
        ("qwen", "Qwen3 14B", "Alibaba", "Ollama, open weights", "Excluded after pilot"),
    ]
    rows = []
    for k, name, dev, acc, role in raters:
        pk, bias = pil.loc[k, "kappa_w_vs_adi_sonnet"], pil.loc[k, "sesgo_nivel_vs_adi_sonnet"]
        if k in tr.index:
            r = tr.loc[k]
            js = f"{val[k]['json_valido_final_pct']:.1f}"
            ret = f"{r.valor:.4f} ({r.brecha_min_dias:.1f})"
        else:
            js, ret = "--", "--"
        rows.append(f"{name} & {dev} & {acc} & {role} & {pk:.3f} & {("$-$" + format(-bias, ".2f")) if bias < 0 else format(bias, "+.2f")} & {js} & {ret}\\\\")
    a3 = ag[(ag.estadistico == "alfa_krippendorff_ordinal") & (ag.panel == "sonnet-openai-gemma")].iloc[0]
    sp = ag[ag.estadistico == "spearman_Do_isco4_con_imputados"]
    sp = sp[~sp.panel.str.contains("panel3")]
    spmin = sp.valor.min()
    gates = [
        ("Valid JSON (final)", "$\\geq 99\\%$", "100\\% for each rater", "Met"),
        ("Test--retest $\\kappa_w$", "$\\geq 0.80$ per rater, gap $\\geq 7$ days",
         f"{tr.valor.min():.4f}--{tr.valor.max():.4f}", "$\\kappa_w \\geq 0.80$ for all; registered gap met by one rater (deviation)"),
        ("Ordinal Krippendorff's $\\alpha$", "$\\geq 0.67$ (target 0.80)",
         f"{a3.valor:.4f} [{a3.ic_lo:.4f}, {a3.ic_hi:.4f}]; pilot {pil_s['alpha_ordinal_dejando_uno_fuera']['qwen']:.3f}",
         "Not met; S0 unchanged, as pre-specified"),
        ("Rank correlation of $D_o$, leave-one-out panels", "$\\geq 0.90$", f"minimum {spmin:.4f}", "Met"),
    ]
    grows = [f"{a} & {b} & {c} & {d}\\\\" for a, b, c, d in gates]
    body = (
        "\\begin{tabular}{@{}L{2.2cm}L{1.45cm}L{2.3cm}L{1.75cm}cccc@{}}\n\\toprule\n"
        " & & & & \\multicolumn{2}{c}{Pilot (50 tasks)} & \\multicolumn{2}{c@{}}{Full run (18,796 tasks)}\\\\\n"
        "\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n"
        "Rater & Developer & Access & Role & \\shortstack{$\\kappa_w$ vs\\\\ADI Sonnet} & \\shortstack{Mean level\\\\difference} & \\shortstack{Valid\\\\JSON (\\%)} & \\shortstack{Test--retest $\\kappa_w$\\\\(gap, days)}\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\n\\medskip\n"
        "\\begin{tabular}{@{}L{3.9cm}L{3.1cm}L{4.2cm}L{4.2cm}@{}}\n\\toprule\n"
        "Quality gate & Criterion & Full-run value & Outcome\\\\\n\\midrule\n"
        + "\n".join(grows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    write("tab3_raters.tex", body)
    print("alpha", a3.valor, "spearman min", spmin, "retest", tr.valor.round(4).to_dict())


if __name__ == "__main__":
    table2(); table3()
