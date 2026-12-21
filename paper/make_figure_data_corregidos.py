"""Write the small data files read by the pgfplots figures of paper/main.tex
(Figure 2, Figure 3 and Figure B.1).

Figure 2 is redrawn in pgfplots from curve_Rc.csv (same values as the
analysis PDF outputs/analysis/nivel_a_salarios_corregidos/fig_curve_Rc.pdf,
which is not modified) so that it carries no internal title and the axis reads
"per achieved human hour".

Reads only (never writes) the official Level A outputs with corrected wages in
outputs/analysis/nivel_a_salarios_corregidos (Madagascar excluded, 87 countries);
writes paper/figures/data/*.dat.
Usage: .venv/bin/python paper/make_figure_data_corregidos.py
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NA = ROOT / "outputs/analysis/nivel_a_salarios_corregidos"
OUT = ROOT / "paper/figures/data"
OUT.mkdir(parents=True, exist_ok=True)
GCODE = {"bajo": "L", "medio_bajo": "LM", "medio_alto": "UM", "alto": "H"}


def fig3() -> None:
    """kappa*_c(q) against log mean hourly wage, W0, one file per q."""
    k = pd.read_csv(NA / "kappa_star.csv")
    k = k[(k.salario == "W0") & (k.nivel == "pais")]
    c = pd.read_csv(NA / "R_E_M_by_country.csv")
    c = c[c.salario == "W0"][["iso3", "grupo", "salario_medio"]]
    assert len(c) == 87 and "MDG" not in set(c.iso3)
    for q in (0.25, 0.5, 0.75):
        d = k[k.q == q].merge(c, left_on="unidad", right_on="iso3", validate="1:1")
        assert len(d) == 87
        d = d.assign(lw=d.salario_medio.map(math.log10), lk=d.kappa_estrella.map(math.log10),
                     g=d.grupo.map(GCODE))
        d[["iso3", "g", "salario_medio", "kappa_estrella", "lw", "lk"]].to_csv(
            OUT / f"fig3_q{int(q * 100):02d}.dat", sep=" ", index=False, float_format="%.6f")
        print("fig3 q", q, "n", len(d), "wage range", d.salario_medio.min(), d.salario_medio.max())


def figB1() -> None:
    """Variance fractions by bootstrap layer, W0, one-at-a-time (as Table B.2)."""
    v = pd.read_csv(NA / "variance_layers.csv")
    v = v[(v.salario == "W0") & (v.metodo == "una_cada_vez")]
    est = ["H1a", "H1b", "H2a", "H3a", "H3b", "H3c", "R[bajo]", "M[bajo]", "E[bajo+medio_bajo]"]
    lab = ["H1a", "H1b", "H2a", "H3a", "H3b", "H3c", "R-low", "M-low", "E-low+lm"]
    layers = ["tareas y calificadores", "equivalencia SOC-ISCO", "κ por clase", "países", "resto no aditivo"]
    rows = []
    for i, (e, l) in enumerate(zip(est, lab)):
        d = v[v.estimando == e].set_index("capa")
        rows.append({"y": len(est) - 1 - i, "label": l,
                     **{f"c{j}": d.loc[c, "fraccion_del_total"] for j, c in enumerate(layers)}})
    pd.DataFrame(rows).to_csv(OUT / "figB1_variance.dat", sep=" ", index=False, float_format="%.6f")
    print("figB1 rows", len(rows))


def fig2() -> None:
    """Group viability curves R_c(kappa), W0, with 95% bands: one line file and one band polygon per group."""
    c = pd.read_csv(NA / "curve_Rc.csv")
    c = c[(c.salario == "W0") & (c.nivel == "grupo")]
    for g, code in GCODE.items():
        d = c[c.unidad == g].sort_values("kappa")
        assert len(d) == 81
        d[["kappa", "R", "ic_lo", "ic_hi"]].to_csv(OUT / f"fig2_{code}.dat", sep=" ", index=False, float_format="%.6f")
        band = pd.concat([d[["kappa", "ic_lo"]].rename(columns={"ic_lo": "v"}),
                          d[["kappa", "ic_hi"]].rename(columns={"ic_hi": "v"}).iloc[::-1]])
        band.to_csv(OUT / f"fig2_{code}_band.dat", sep=" ", index=False, float_format="%.6f")
        print("fig2", code, "R range", d.R.min(), d.R.max())


if __name__ == "__main__":
    fig2(); fig3(); figB1()
