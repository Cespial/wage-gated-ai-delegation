"""Read-only checks for the 22 corrections (Fable review 21, 21 Dec 2026).

Reads outputs/analysis/nivel_a_salarios_corregidos/ and
outputs/analysis/nivel_a_pre_correccion_salarios/ (never writes there).
Prints a JSON summary and, with --claims, appends the derived figures to
outputs/claims.jsonl (same fields as the other entries).
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "outputs/analysis/nivel_a_salarios_corregidos"
P = ROOT / "outputs/analysis/nivel_a_pre_correccion_salarios"
GROUPS = ["bajo", "medio_bajo", "medio_alto", "alto"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


out = {}

# 1. Null rule (point criterion: M >= 0.9 in all four income groups) over the spec curve
sc = pd.read_csv(C / "spec_curve.csv")
ok = sc[sc["estado"] == "ok"].copy()
mcols = [f"M[{g}]" for g in GROUPS]
ok["regla"] = (ok[mcols] >= 0.9).all(axis=1)
eje = ok[ok["bloque"] == "eje"]
out["null_rule"] = {
    "n_specs_ok": int(len(ok)),
    "n_met": int(ok["regla"].sum()),
    "share_met": float(ok["regla"].mean()),
    "n_axis_ok": int(len(eje)),
    "n_axis_met": int(eje["regla"].sum()),
    "n_axis_not_available": int(((sc["bloque"] == "eje") & (sc["estado"] != "ok")).sum()),
    "n_core": int((ok["bloque"] == "nucleo").sum()),
    "S0_met": bool(ok.loc[ok["bloque"] == "S0", "regla"].iloc[0]),
    "axis_failures": [
        {"eje": r.eje, "etiqueta": r.etiqueta, **{g: round(float(r[f"M[{g}]"]), 3) for g in GROUPS}}
        for _, r in eje[~eje["regla"]].iterrows()
    ],
}

# 2. Romano-Wolf p-values
tf = pd.read_csv(C / "tests_family.csv")
out["romano_wolf"] = {r.hipotesis: round(float(r.p_rw), 3) for _, r in tf.iterrows()}

# 5. H3a same-side share
ss = pd.read_csv(C / "spec_summary.csv").set_index("estimando")
out["same_side"] = {k: float(v) for k, v in ss["frac_mismo_lado_que_S0"].items()}

# 6. Hourly vs monthly origin
ro = pd.read_csv(C / "robustness_origen_ingreso.csv").dropna(subset=["R_horario", "R_mensual"])
ro["diff"] = (ro["R_mensual"] - ro["R_horario"])
diff = ro[ro["diff"].abs() > 1e-9]
out["origin"] = {
    "n_both": int(len(ro)),
    "n_differ": int(len(diff)),
    "differ_iso3": sorted(diff["iso3"].tolist()),
    "max_abs_diff": float(diff["diff"].abs().max()),
    "max_abs_diff_iso3": diff.loc[diff["diff"].abs().idxmax(), "iso3"],
    "mean_abs_diff_among_differ": float(diff["diff"].abs().mean()),
    "diffs": {r.iso3: round(float(r["diff"]), 4) for _, r in diff.iterrows()},
}

# 7. First run verdicts vs corrected
pt = pd.read_csv(P / "tests_family.csv").set_index("hipotesis")
ct = tf.set_index("hipotesis")
out["first_run"] = {
    "verdicts_first": pt["veredicto"].to_dict(),
    "verdicts_corrected": ct["veredicto"].to_dict(),
    "same_verdicts": bool((pt["veredicto"] == ct["veredicto"]).all()),
    "null_rule_first": bool(pd.read_csv(P / "null_rule.csv")["cumple"].all()),
    "null_rule_corrected": bool(pd.read_csv(C / "null_rule.csv")["cumple"].all()),
}

# 9. Measured class costs vs mean wages
rc = pd.read_csv(C / "R_E_M_by_country.csv")
w0 = rc[rc["salario"] == "W0"]
kb = pd.read_csv(C / "kappa_by_class.csv")
kcol = [c for c in kb.columns if "kappa" in c.lower()]
out["wages"] = {
    "n_countries": int(len(w0)),
    "min_mean_wage": float(w0["salario_medio"].min()),
    "min_mean_wage_iso3": w0.loc[w0["salario_medio"].idxmin(), "iso3"],
    "kappa_by_class_columns": list(kb.columns),
}
out["hashes"] = {f: sha(C / f) for f in ["spec_curve.csv", "tests_family.csv", "robustness_origen_ingreso.csv",
                                          "spec_summary.csv", "R_E_M_by_country.csv"]}

print(json.dumps(out, indent=1, ensure_ascii=False, default=str))

if "--claims" in sys.argv:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    script = "paper/check_22_corrections.py"
    rows = [
        ("wd.paper.null_rule.specs_met", out["null_rule"]["n_met"], "spec_curve.csv"),
        ("wd.paper.null_rule.specs_available", out["null_rule"]["n_specs_ok"], "spec_curve.csv"),
        ("wd.paper.null_rule.axis_met", out["null_rule"]["n_axis_met"], "spec_curve.csv"),
        ("wd.paper.null_rule.axis_available", out["null_rule"]["n_axis_ok"], "spec_curve.csv"),
        ("wd.paper.origin.n_both", out["origin"]["n_both"], "robustness_origen_ingreso.csv"),
        ("wd.paper.origin.n_differ", out["origin"]["n_differ"], "robustness_origen_ingreso.csv"),
        ("wd.paper.origin.max_abs_diff_R", out["origin"]["max_abs_diff"], "robustness_origen_ingreso.csv"),
        ("wd.paper.wages.min_mean_wage_usd", out["wages"]["min_mean_wage"], "R_E_M_by_country.csv"),
    ]
    with open(ROOT / "outputs/claims.jsonl", "a") as fh:
        for cid, val, f in rows:
            fh.write(json.dumps({"id": cid, "valor": val, "script": script, "commit": commit,
                                 "datos": f"outputs/analysis/nivel_a_salarios_corregidos/{f}",
                                 "sha256_datos": sha(C / f), "fecha": "2026-12-21"}) + "\n")
    print(f"appended {len(rows)} claims", file=sys.stderr)
