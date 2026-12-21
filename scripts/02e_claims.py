"""Registra en outputs/claims.jsonl las cifras de la fase 02 (id, valor, script, commit, hash de datos). Reemplaza las entradas fase02.* previas."""
import hashlib, json, os, subprocess
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
try: commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "sin_commit"
except Exception: commit = "sin_commit"
C = json.load(open("outputs/tables/coverage_summary.json")); X = json.load(open("outputs/tables/crosswalk_quality.json")); O = json.load(open("outputs/tables/oews_quality.json"))
E2 = "data/raw/ilostat/EMP_TEMP_SEX_OC2_NB_A_2026-12-14.csv.gz"; BL = "data/raw/crosswalks/ISCO_SOC_Crosswalk.xls"; AD = "data/raw/adi/release_v2026.1/adi_pais.csv"; OW = "data/raw/oews/oesm25all.zip"
G = C["por_grupo"]; R = [
 ("fase02.nivelA.d6_estricto.paises", C["total"]["d6_strict"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_cualquier_anio.paises", C["total"]["d6_anyyear"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_estricto.bajo", G["low"]["d6_strict"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_estricto.medio_bajo", G["lower-middle"]["d6_strict"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_estricto.medio_alto", G["upper-middle"]["d6_strict"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_estricto.alto", G["high"]["d6_strict"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_estricto.ingreso_por_horas_mensual", C["strict_origen"].get("mensual/horas", 0), "scripts/02b_coverage_matrix.py", E2),
 ("fase02.adi.paises_1digito", 146 - C["total"]["d6_res2d"], "scripts/02b_coverage_matrix.py", AD),
 ("fase02.bls.pares", X["bls_pares_tras_expandir_3d"], "scripts/02c_crosswalk_adi.py", BL),
 ("fase02.bls.pct_pares_m_a_m", round(100 * X["bls_rel_share_pares"]["m:m"], 2), "scripts/02c_crosswalk_adi.py", BL),
 ("fase02.bls.pct_pares_1_a_1", round(100 * X["bls_rel_share_pares"]["1:1"], 2), "scripts/02c_crosswalk_adi.py", BL),
 ("fase02.bls.pct_soc_a_varios_isco4", X["bls_soc_a_mas_de_un_isco_4d_pct"], "scripts/02c_crosswalk_adi.py", BL),
 ("fase02.adi.isco_reproducidos", X["isco_reproducidos"], "scripts/02c_crosswalk_adi.py", AD),
 ("fase02.adi.pais_max_dif_l2", round(X["pais_d1_max_dif"], 6), "scripts/02c_crosswalk_adi.py", AD),
 ("fase02.oews.r_min", round(O["r_min"][1], 4), "scripts/02d_oews_relative_wages.py", OW),
 ("fase02.oews.r_max", round(O["r_max"][1], 4), "scripts/02d_oews_relative_wages.py", OW),
 ("fase02.nivelA.d6_inf.paises", C["d6_inf_total"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_inf.alto", C["d6_inf_por_grupo"].get("high", 0), "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_inf.medio_alto", C["d6_inf_por_grupo"].get("upper-middle", 0), "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_inf.medio_bajo", C["d6_inf_por_grupo"].get("lower-middle", 0), "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.d6_inf.bajo", C["d6_inf_por_grupo"].get("low", 0), "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.inf2_gt5pct_sin_clasif", C["strict_inf2_gt5pct"], "scripts/02b_coverage_matrix.py", E2),
 ("fase02.nivelA.pct_empleo_adi_cubierto", C["strict_pct_empleo_adi"], "scripts/02b_coverage_matrix.py", AD),
 ("fase02.nivelA.ear_por_sexo_ge8", C["strict_ear_por_sexo_ge8"], "scripts/02b_coverage_matrix.py", E2)]
old = [l for l in open("outputs/claims.jsonl")] if os.path.exists("outputs/claims.jsonl") else []
old = [l for l in old if not json.loads(l)["id"].startswith("fase02.")]
with open("outputs/claims.jsonl", "w") as f:
    for l in old: f.write(l)
    for i, v, s, d in R: f.write(json.dumps({"id": i, "valor": v, "script": s, "commit": commit, "datos": d, "sha256_datos": h(d), "fecha": "2026-12-14"}, ensure_ascii=False) + "\n")
print(len(R), "claims")
