# Technically delegable, economically viable? Wage-gated exposure to AI-agent delegation, informality and gender in 88 economies

Replication deposit for the Level A analysis: code and derived tables. Prepared by the authors for peer review. This copy is anonymised: author names, e-mails and local paths were removed or replaced by "autor principal" (lead author).

## Contents

| Path | Content |
|---|---|
| `analysis/` | Level A analysis code (`wd_run.py` and modules) and tests. `wd_level_b.py` is included for completeness; Level B was not run. |
| `scripts/` | Data download (`download_data.sh`), coverage, crosswalks, consensus of raters, agent sample, country panel and agent-run tables, plus tests. |
| `data/interim/`, `data/processed/` | Derived inputs of the analysis: task links and metadata (`04c_BLS_v2`), country panel with converted wages (`04d_definitivo_v3`), ADI aggregates, occupation weights, OEWS relative wages, price table. |
| `outputs/consensus/` | Consensus of the three raters (panel of retests used by the reported run, and the earlier panel) and the agent sample. |
| `outputs/tables/` | Derived tables, including the table of official agent runs. |
| `outputs/analysis/nivel_a_salarios_corregidos/` | Results of the reported official Level A run (B = 1,000, seed 20261214), after the correction of earnings series published in euros and the declared exclusion of Madagascar. |
| `outputs/analysis/nivel_a/`, `outputs/analysis/nivel_a_pre_correccion_salarios/`, `outputs/analysis/GATE.json` | Earlier Level A runs and the gate file, kept for traceability. |
| `outputs/runs/agentes_oficial/` | Ledgers and logs of the official agent batches. |
| `outputs/claims.jsonl` | Registry of reported figures. |
| `paper/` | Anonymised manuscript source (`main_anon.tex`), bibliography, compiled bibliography, tables, figures and the scripts that build them. |
| `docs/deviations.md` | Log of deviations from the preregistration. |
| `docs/decisions.md` | Extract of the registered decisions (PA-*, PN-*, P04-*), without names. |
| `docs/prereg_anon/` | Anonymised copy of the preregistration (Spanish and English translation). |
| `requirements.txt` | Python packages. |
| `MANIFEST_SHA256.txt` | SHA-256 of every file in this deposit. |

## Data not included

Raw source files are not included. Download them with `scripts/download_data.sh` (add `WD_UA` to set a User-Agent if needed):

- **ADI v2026.1**: Zenodo record 23552918, doi:10.5281/zenodo.23552918 (CC BY 4.0). The Level A run reads `data/raw/adi/release_v2026.1/adi_tarea.csv` and `ratings_haiku.jsonl.gz`. In this copy, the release tables and the rubric are copied from the Zenodo archive instead of the authors' GitHub repository.
- **ILOSTAT**: ILOSTAT bulk files listed in the script (CC BY 4.0).
- **World Bank WDI**: CPI, official exchange rates, PPP conversion factors and GDP per capita (CC BY 4.0; the CPI and exchange-rate series come from IMF International Financial Statistics).
- **O*NET 30.2** (CC BY 4.0), **BLS** crosswalk and OEWS (US public domain).

No household microdata are included: Level B was not run.

## Reproduction

1. Create a Python environment and install `requirements.txt`.
2. Run `./scripts/download_data.sh` to obtain the raw sources.
3. Rebuild derived inputs with the scripts in `scripts/` (02a–02d, 03a–03b, 04a–04e), in numeric order.
4. Run the official Level A analysis with the arguments recorded in `outputs/analysis/nivel_a_salarios_corregidos/run_manifest.json` (decision values in `docs/decisions.md`):

```
python -I analysis/wd_run.py --oficial --out-dir outputs/analysis/nivel_a_rerun \
  --consenso outputs/consensus/panel3_retests/consensus_3raters.parquet \
  --ratings outputs/consensus/panel3_retests/ratings_long.parquet \
  --acuerdo outputs/consensus/panel3_retests/agreement.csv \
  --man04a outputs/consensus/panel3_retests/run_manifest.json \
  --man04b outputs/consensus/agentes/run_manifest_04b.json \
  --muestra outputs/consensus/agentes/agent_sample_newconsensus.csv \
  --clases outputs/consensus/agentes/agent_task_classes_newconsensus.parquet \
  --tareas-meta data/interim/04c_BLS_v2/tasks_meta.parquet \
  --enlaces data/interim/04c_BLS_v2/pairs_links.parquet \
  --inf04c data/interim/04c_BLS_v2/pairs_links_report.json \
  --panel data/interim/04d_definitivo_v3/country_panel.parquet \
  --inf04d data/interim/04d_definitivo_v3/country_panel_report.json \
  --ejecuciones outputs/tables/agent_runs.parquet \
  --inf04e outputs/tables/agent_runs_report.json \
  --pesos4 data/processed/isco4_weights.parquet \
  --oews data/processed/oews_relative_wages.parquet \
  --precios data/processed/price_table.csv \
  --adi data/raw/adi/release_v2026.1/adi_tarea.csv \
  --haiku data/raw/adi/release_v2026.1/ratings_haiku.jsonl.gz \
  --pa2 correr_y_rehacer --pa3 sorteo --pa4 onet_soc --pa5-dirichlet por_soc --pa5-r fija \
  --pa6 media_Mc --pa7-criterio puntual --pa7-grupos cuatro --pa8 union --pa9 excluir \
  --pa10 ponderada --pa11 estudentizado --pa12 una_cada_vez --pa13 ejes_y_nucleo --pa14 clase \
  --pa15 no_viables --pa16 base --pa17 promedio --pn1 BLS --pn2 comun --pn4 mediana_simple \
  --pn6 respaldo_1_digito --pn7 excluir
```

Limitations of this anonymised copy:

- The official mode checks that `docs/prereg.md` has SHA-256 `778adde31f52cbcf8106901347549bc71b87ef9746023a5a57310893ace28147`. The frozen preregistration names the authors, so only its anonymised copy is included (`docs/prereg_anon/`). The frozen file will be provided to the editors.
- Some code files were edited only in comments, messages and paths to remove identifying information. Their SHA-256 therefore differs from the hashes recorded in `outputs/analysis/GATE.json` and in the run manifests, and the official code check will stop. The recorded results are included unchanged apart from the redactions listed below.
- Redactions: the first name of the lead author, which appeared in code comments, messages and logs, was replaced by "autor principal"; the personal e-mail in the download User-Agent removed; local paths `/Users/.../next-paper/` removed from two consensus validation reports; paths under a local symlinked folder rewritten as `data/raw/adi/` in run manifests; the folder pattern of the unzipped ADI archive generalised.

## Claims registry

`outputs/claims.jsonl` contains duplicate ids (7,327 of 9,297 ids appear more than once, at most twice). When an id appears more than once, the last occurrence is the current value.

## Licences

- Code: MIT License (`LICENSE`), copyright the authors.
- Derived tables and documentation: CC BY 4.0 (`LICENSE_CC-BY-4.0.md`), with attribution to the sources below.
- ILOSTAT: CC BY 4.0 (ILOSTAT data licensing, ILO). Cite ILOSTAT.
- World Bank WDI: CC BY 4.0 (World Bank Data Catalog). CPI and official exchange rates are IMF International Financial Statistics series redistributed through WDI.
- O*NET 30.2: CC BY 4.0, US Department of Labor, Employment and Training Administration.
- BLS: US public domain.
- ADI v2026.1: CC BY 4.0 (Zenodo record 23552918).
- Occupation weights `w_geih_co`: computed by the pipeline from aggregates in the ADI v2026.1 release (`salidas/indice_isco_detalle.csv`), not from household microdata. DANE permits use of its information with the citation "Fuente: Departamento Administrativo Nacional de Estadística: www.dane.gov.co".
