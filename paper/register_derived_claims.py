"""Register in outputs/claims.jsonl the derived figures cited in paper/main.tex
that are not produced directly by analysis/wd_run.py (listo_envio, 21 Dec 2026).

Read-only on every input: outputs/analysis/nivel_a_salarios_corregidos/,
outputs/consensus/panel3_retests/agreement.csv, the D19 call ledgers,
outputs/runs/agentes_oficial/costo_fijo_informe.json,
outputs/tables/agent_runs_report.json and docs/decisions.md.
Only appends to outputs/claims.jsonl, and only ids not yet present
(idempotent). Never rewrites existing entries.

Usage:
  .venv/bin/python paper/register_derived_claims.py            # print values, check text
  .venv/bin/python paper/register_derived_claims.py --write    # also append new ids

Every entry has the fields of the existing ones (id, valor, script, commit,
datos, sha256_datos, fecha) plus "fuente" (how the value is obtained). When a
value comes from several files, "datos" lists them separated by " + " and
"sha256_datos" is the SHA-256 of their bytes concatenated in that order.
The commit is fixed to 50cb8cf (HEAD when the figures were computed; the
script itself is not yet versioned there; see outputs/runs/listo_envio/30_opus.md).
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "outputs/analysis/nivel_a_salarios_corregidos"
CLAIMS = ROOT / "outputs/claims.jsonl"
TEX = ROOT / "paper/main.tex"
SCRIPT = "paper/register_derived_claims.py"
COMMIT = "50cb8cf8e1d825235ddc0566b6ded21aa37f1574"
FECHA = "2026-12-21"
GROUPS = ["bajo", "medio_bajo", "medio_alto", "alto"]
LEDGERS_CLAUDE = ["outputs/api_raw/ledger/claude.jsonl"] + [
    f"outputs/runs/agentes_oficial/ledger_lote0{i}/claude.jsonl" for i in range(2, 7)]
LEDGERS_CODEX = [p.replace("claude.jsonl", "codex.jsonl") for p in LEDGERS_CLAUDE]


def rel(p: Path | str) -> str:
    return str(Path(p).resolve().relative_to(ROOT)) if Path(p).is_absolute() else str(p)


def sha_files(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


rows: list[dict] = []
# (text fragment in main.tex, formatted value) pairs checked at the end
checks: list[tuple[str, str]] = []


def add(cid: str, val, datos: list[str], fuente: str, texto: str | None = None):
    if isinstance(val, float) and val.is_integer() and "n_" in cid:
        val = int(val)
    rows.append({"id": cid, "valor": val, "script": SCRIPT, "commit": COMMIT,
                 "datos": " + ".join(datos), "sha256_datos": sha_files(datos),
                 "fecha": FECHA, "fuente": fuente})
    if texto is not None:
        checks.append((cid, texto))


A = "outputs/analysis/nivel_a_salarios_corregidos/"

# ---------------------------------------------------------------- 1. viability curve (Figure 2, §6.2)
cv = pd.read_csv(C / "curve_Rc.csv")
g = cv[(cv.salario == "W0") & (cv.nivel == "grupo")]
first_below = {}
for grp in GROUPS:
    d = g[g.unidad == grp].sort_values("kappa").reset_index(drop=True)
    below = d.index[d.R < 0.99]
    i = int(below[0])
    first_below[grp] = float(d.kappa[i])
    last_ok = float(d.kappa[i - 1])
    assert (d.R[:i] >= 0.99).all()
    add(f"wd.paper.curve.W0.{grp}.kappa_last_R_ge_0.99", last_ok, [A + "curve_Rc.csv"],
        "largest grid kappa up to which the group curve R_c(kappa) (W0, mean of country curves) stays >= 0.99",
        {"bajo": "US\\$0.18", "medio_bajo": "US\\$0.18", "medio_alto": "US\\$0.50", "alto": "US\\$2.24"}[grp])
k_first = min(first_below.values())
add("wd.paper.curve.W0.kappa_first_any_group_below_0.99", k_first, [A + "curve_Rc.csv"],
    "first grid kappa at which any income-group curve (W0) falls below 0.99", "below US\\$0.20, the first grid point")
for grp, txt in [("bajo", "low-income curve is 0.77"), ("medio_bajo", "lower-middle curve 0.93")]:
    d = g[g.unidad == grp]
    r = d.iloc[(d.kappa - 0.32).abs().argsort()[:1]]
    add(f"wd.paper.curve.W0.{grp}.R_at_kappa_0.316", float(r.R.iloc[0]), [A + "curve_Rc.csv"],
        f"R of the group curve at the grid point kappa = {float(r.kappa.iloc[0]):.4f} (text: US$0.32)", txt)

# ---------------------------------------------------------------- 2. Table 6 medians and ratios
ks = pd.read_csv(C / "kappa_star.csv")
km = ks[(ks.salario == "W0") & (ks.nivel == "grupo_mediana")].set_index(["unidad", "q"])["kappa_estrella"]
ratios = []
for q in (0.25, 0.5, 0.75):
    r = float(km[("alto", q)] / km[("bajo", q)])
    ratios.append(r)
    add(f"wd.paper.kstar.W0.median_ratio_alto_bajo.q{q}", r, [A + "kappa_star.csv"],
        "median kappa*_c(q) of high-income countries / median of low-income countries")
add("wd.paper.kstar.W0.median_ratio_alto_bajo.min", min(ratios), [A + "kappa_star.csv"],
    "minimum over q of the high/low median ratio", "between 14 and 32 times")
add("wd.paper.kstar.W0.median_ratio_alto_bajo.max", max(ratios), [A + "kappa_star.csv"],
    "maximum over q of the high/low median ratio", "between 14 and 32 times")
for grp, txt in [("bajo", "US\\$0.60 per achieved human hour in the median low-income"),
                 ("medio_bajo", "US\\$0.79 in the median lower-middle"),
                 ("medio_alto", "US\\$2.24 in the median upper-middle"),
                 ("alto", "US\\$12.59 in the median high-income")]:
    add(f"wd.paper.kstar.W0.{grp}.median_q0.5", float(km[(grp, 0.5)]), [A + "kappa_star.csv"],
        "median across countries of kappa*_c(0.5) (duplicate of wd.kappa_star.W0.grupo_mediana, cited in §6.2)", txt)
add("wd.paper.kstar.W0.bajo.median_q0.25", float(km[("bajo", 0.25)]), [A + "kappa_star.csv"],
    "median across low-income countries of kappa*_c(0.25)", "about US\\$1.12 per achieved hour only a quarter")

# ---------------------------------------------------------------- 3. measured class costs (§4.1, §6.2)
kb = pd.read_csv(C / "kappa_by_class.csv")
sel = kb[(kb.generador == "ambos") & (kb.elegida == True)]  # noqa: E712
n_classes = kb[kb.generador == "ambos"].clase.nunique()
fin = sel[sel.kappa.apply(lambda x: x != float("inf"))]
add("wd.paper.classcost.n_classes", int(n_classes), [A + "kappa_by_class.csv"], "cost classes", "14 cost classes")
add("wd.paper.classcost.n_finite", int(len(fin)), [A + "kappa_by_class.csv"],
    "classes with an eligible configuration (finite selected kappa_k)", "other 13 classes")
add("wd.paper.classcost.min", float(fin.kappa.min()), [A + "kappa_by_class.csv"],
    "minimum selected kappa_k (US$ per achieved human hour)", "US\\$0.019")
add("wd.paper.classcost.max", float(fin.kappa.max()), [A + "kappa_by_class.csv"],
    "maximum finite selected kappa_k", "US\\$0.311")
add("wd.paper.classcost.n_below_first_grid_point_below_0.99", int((fin.kappa < k_first).sum()),
    [A + "kappa_by_class.csv", A + "curve_Rc.csv"],
    "finite class costs below the first grid point at which any group curve falls below 0.99 (US$0.1995)",
    "Twelve of the 13 finite class costs are below US\\$0.20")
add("wd.paper.classcost.n_selected_haiku", int((fin.config == "claude-haiku-5-5").sum()),
    [A + "kappa_by_class.csv"], "classes whose selected configuration is Haiku 5.5", "Haiku 5.5 in three")
add("wd.paper.classcost.n_selected_sonnet", int((fin.config == "claude-sonnet-5-5").sum()),
    [A + "kappa_by_class.csv"], "classes whose selected configuration is Sonnet 5.5", "Sonnet 5.5 in ten")
MAX_CLASS = str(fin.loc[fin.kappa.idxmax(), "clase"])  # printed below; text: "partially delegable short tasks of interacting with others"

# ---------------------------------------------------------------- 4. M_c by country (§6.3)
rc = pd.read_csv(C / "R_E_M_by_country.csv")
w0 = rc[rc.salario == "W0"]
add("wd.paper.Mc.W0.n_countries", int(len(w0)), [A + "R_E_M_by_country.csv"], "countries analysed (W0)")
add("wd.paper.Mc.W0.n_equal_1", int((w0.M_T >= 1 - 1e-9).sum()), [A + "R_E_M_by_country.csv"],
    "countries with M_c = 1 at measured costs (W0); text says 'most countries'", "equals 1 in most countries")
low = w0[w0.M_T < 0.9].sort_values("M_T")
add("wd.paper.Mc.W0.n_below_0.9", int(len(low)), [A + "R_E_M_by_country.csv"],
    "countries with M_c < 0.9 (W0)", "below 0.9 in four countries")
for _, r in low.iterrows():
    add(f"wd.paper.Mc.W0.{r.iso3}", float(r.M_T), [A + "R_E_M_by_country.csv"], f"M_c of {r.iso3} (W0)",
        {"RWA": "Rwanda (0.776)", "NGA": "Nigeria (0.833)", "AGO": "Angola (0.850)", "ETH": "Ethiopia (0.874)"}.get(r.iso3))

# ---------------------------------------------------------------- 5. null rule in the core grid (registered only)
sc = pd.read_csv(C / "spec_curve.csv")
ok = sc[sc.estado == "ok"].copy()
ok["regla"] = (ok[[f"M[{x}]" for x in GROUPS]] >= 0.9).all(axis=1)
core = ok[ok.bloque == "nucleo"]
main = core[core.kappa == "G2-1"]
alt = core[core.kappa != "G2-1"]
for cid, v, f in [("wd.paper.null_rule.core_main_formula_met", int(main.regla.sum()), "core specs with the main cost formula (G2-1) meeting the null rule"),
                  ("wd.paper.null_rule.core_main_formula_n", int(len(main)), "core specs with the main cost formula"),
                  ("wd.paper.null_rule.core_alt_formula_met", int(alt.regla.sum()), "core specs with an alternative cost formula meeting the null rule"),
                  ("wd.paper.null_rule.core_alt_formula_n", int(len(alt)), "core specs with an alternative cost formula"),
                  ("wd.paper.null_rule.n_axis_not_available", int((sc.estado != "ok").sum()), "spec-curve rows not available (ESCO taxonomy only)")]:
    add(cid, v, [A + "spec_curve.csv"], f + " (not cited in the text)")

# ---------------------------------------------------------------- 6. call ledgers and budgets (Appendix A)
def nlines(p):
    return sum(1 for _ in open(ROOT / p))


ncl = [nlines(p) for p in LEDGERS_CLAUDE]
ncx = [nlines(p) for p in LEDGERS_CODEX]
add("wd.paper.calls.claude_code.total", sum(ncl), LEDGERS_CLAUDE,
    "lines of the D19 Claude Code ledgers (main ledger from 17 Dec 2026 16:50 + batch ledgers 2-6)", "3,393 calls through Claude Code")
add("wd.paper.calls.claude_code.main_ledger", ncl[0], LEDGERS_CLAUDE[:1],
    "main ledger: 1,880 Sonnet retests, 6 empty-task runs, batch 1 and retries")
add("wd.paper.calls.claude_code.batches_2_6", sum(ncl[1:]), LEDGERS_CLAUDE[1:], "batch ledgers 2-6")
add("wd.paper.calls.codex.total", sum(ncx), LEDGERS_CODEX,
    "lines of the D19 Codex ledgers (main + batches 2-6)", "22,752 through the Codex")
add("wd.paper.calls.codex.main_ledger", ncx[0], LEDGERS_CODEX[:1],
    "main ledger: full rating run (18,746 tasks + 1 retry), 1,880 retests, batch 1")
add("wd.paper.calls.codex.batches_2_6", sum(ncx[1:]), LEDGERS_CODEX[1:], "batch ledgers 2-6")
first_ts = json.loads(open(ROOT / LEDGERS_CLAUDE[0]).readline())["ts"]
assert first_ts.startswith("2026-12-17"), first_ts

dec = (ROOT / "docs/decisions.md").read_text()
m = re.search(r"Tope: 3\.600 llamadas de Claude Code y 24\.600 de Codex", dec)
assert m
add("wd.paper.calls.budget.claude_code", 3600, ["docs/decisions.md"],
    "approved cap, docs/decisions.md D19 ('Tope: 3.600 llamadas de Claude Code y 24.600 de Codex')", "3,600 calls through Claude Code")
add("wd.paper.calls.budget.codex", 24600, ["docs/decisions.md"], "approved cap, docs/decisions.md D19", "24,600 through the Codex")
m = re.search(r"Claude Code 1\.880 retest \+ 1\.200 agentes \+ 300 instancias = 3\.380.*?"
              r"Codex 20\.676 calificación \+ 300 instancias \+ 600 h_inst \+ 1\.200 juez = 22\.776.*?"
              r"Gemma 20\.676 calificación \+ 600 h_inst = 21\.276", dec)
assert m, "planned-use line not found in docs/decisions.md"
assert 1880 + 1200 + 300 == 3380 and 20676 + 300 + 600 + 1200 == 22776 and 20676 + 600 == 21276
for cid, v, t in [("claude_code", 3380, "3,380 Claude Code calls"), ("codex", 22776, "22,776 Codex calls"),
                  ("gemma", 21276, None)]:
    add(f"wd.paper.calls.planned.{cid}", v, ["docs/decisions.md"],
        "planned use with G2b-2, docs/decisions.md ('Llamadas con G2b-2')", t)
assert re.search(r"recargué treinta dólares a runpod", dec) and re.search(r"tope duro explícito de \*\*US\$ 10\*\*", dec)
add("wd.paper.gpu.funding_usd", 30, ["docs/decisions.md"], "RunPod top-up, docs/decisions.md (18 Dec 2026)", "funded with US\\$30")
add("wd.paper.gpu.initial_cap_usd", 10, ["docs/decisions.md"], "initial hard cap, docs/decisions.md (17 Dec 2026)", "initial cap of US\\$10")

# ---------------------------------------------------------------- 7. Haiku tier and fixed cost (§4.3, Appendix A)
ar = json.loads((ROOT / "outputs/tables/agent_runs_report.json").read_text())["tramo_haiku"]
AR = ["outputs/tables/agent_runs_report.json"]
for cid, v, t in [("runs", ar["ejecuciones"], "All 600 Haiku runs"), ("lower_tier", ar["tramo_bajo"], None),
                  ("higher_tier", ar["tramo_alto"], None),
                  ("lower_tier_with_call_gt_100k", ar["tramo_bajo_con_alguna_llamada_mayor_100k"], "In three of them"),
                  ("cost_gross_usd", ar["costo_total_usd_1h"]["aplicado"]["bruto"], "US\\$7.81 gross"),
                  ("cost_net_usd", ar["costo_total_usd_1h"]["aplicado"]["neto"], "US\\$7.38 net"),
                  ("cost_gross_high_tier_usd", ar["costo_total_usd_1h"]["otro_tramo"]["bruto"], "US\\$39.07"),
                  ("cost_net_high_tier_usd", ar["costo_total_usd_1h"]["otro_tramo"]["neto"], "US\\$36.92")]:
    add(f"wd.paper.haiku_tier.{cid}", v, AR, "agent_runs_report.json, tramo_haiku", t)
cf = json.loads((ROOT / "outputs/runs/agentes_oficial/costo_fijo_informe.json").read_text())["repeticiones"]
for mdl, t in [("claude-haiku-5-5", "US\\$0.00071804 for Haiku"), ("claude-sonnet-5-5", "US\\$0.0106774 for Sonnet")]:
    add(f"wd.paper.fixed_cost.{mdl}.median_usd", statistics.median(r["costo_lista_usd"] for r in cf[mdl]),
        ["outputs/runs/agentes_oficial/costo_fijo_informe.json"], "median list cost of 3 empty-task runs", t)

# ---------------------------------------------------------------- 8. rater validation (§5.4, Table 1)
ag = pd.read_csv(ROOT / "outputs/consensus/panel3_retests/agreement.csv")
AG = ["outputs/consensus/panel3_retests/agreement.csv"]


def agv(stat, panel, col="valor"):
    return float(ag[(ag.estadistico == stat) & (ag.panel == panel)][col].iloc[0])


for cid, v, t in [
        ("alpha.panel3", agv("alfa_krippendorff_ordinal", "sonnet-openai-gemma"), "0.6547"),
        ("alpha.panel3.ic_lo", agv("alfa_krippendorff_ordinal", "sonnet-openai-gemma", "ic_lo"), "0.6468"),
        ("alpha.panel3.ic_hi", agv("alfa_krippendorff_ordinal", "sonnet-openai-gemma", "ic_hi"), "0.6621"),
        ("alpha.sonnet_openai", agv("alfa_krippendorff_ordinal", "sonnet-openai"), "0.7003"),
        ("alpha.openai_gemma", agv("alfa_krippendorff_ordinal", "openai-gemma"), "0.6785"),
        ("alpha.sonnet_gemma", agv("alfa_krippendorff_ordinal", "sonnet-gemma"), "0.5655"),
        ("retest.sonnet.kappa", agv("kappa_w_test_retest", "sonnet"), "0.9140"),
        ("retest.openai.kappa", agv("kappa_w_test_retest", "openai"), "0.9437"),
        ("retest.gemma.kappa", agv("kappa_w_test_retest", "gemma"), "0.9849"),
        ("retest.sonnet.gap_days", agv("kappa_w_test_retest", "sonnet", "brecha_min_dias"), "57.57 days"),
        ("retest.openai.gap_days", agv("kappa_w_test_retest", "openai", "brecha_min_dias"), "2.13"),
        ("retest.gemma.gap_days", agv("kappa_w_test_retest", "gemma", "brecha_min_dias"), "1.89 days")]:
    add(f"wd.paper.validation.{cid}", v, AG, "agreement.csv (full run, 18,796 tasks; retests 1,880)", t)
sp = ag[ag.estadistico == "spearman_Do_isco4_con_imputados"].sort_values("valor").iloc[0]
add("wd.paper.validation.spearman_Do_min", float(sp.valor), AG, f"lowest Spearman of D_o, pair {sp.panel}", "0.9816")
add("wd.paper.validation.spearman_Do_min.p2_5", float(sp.ic_lo), AG, "bootstrap 2.5th percentile (not a CI)", "0.9650")
add("wd.paper.validation.spearman_Do_min.p97_5", float(sp.ic_hi), AG, "bootstrap 97.5th percentile (not a CI)", "0.9783")

# ---------------------------------------------------------------- output
tex = TEX.read_text()
bad = [(cid, t) for cid, t in checks if t and t not in tex]
for r in rows:
    print(f"{r['id']:<62} {r['valor']}")
print(f"\n{len(rows)} derived figures; text fragments checked: {len([c for c in checks if c[1]])}; missing in main.tex: {len(bad)}")
for b in bad:
    print("  MISSING:", b)

if "--write" in sys.argv:
    present = {json.loads(l)["id"] for l in open(CLAIMS)}
    new = [r for r in rows if r["id"] not in present]
    with open(CLAIMS, "a") as fh:
        for r in new:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"appended {len(new)} new ids ({len(rows) - len(new)} already present)", file=sys.stderr)
