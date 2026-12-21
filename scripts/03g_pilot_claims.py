"""Registra en outputs/claims.jsonl las cifras del piloto de recalificación (50 tareas) y de la estimación de escala.

Lee solo salidas ya calculadas por 03d_agreement.py y 03f_scale_estimate.py; no recalcula nada.
Idempotente: reemplaza las entradas con prefijo "fase03.piloto." y "fase03.escala.".
"""
import csv, datetime, hashlib, json, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "outputs/pilot"
CLAIMS = ROOT / "outputs/claims.jsonl"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                        capture_output=True, text=True, check=True).stdout.strip()
hoy = datetime.date.today().isoformat()
nuevas = []


def add(cid, valor, script, datos):
    nuevas.append({"id": cid, "valor": valor, "script": script, "commit": commit,
                   "datos": str(datos.relative_to(ROOT)), "sha256_datos": sha(datos), "fecha": hoy})


agr = P / "rating_pilot_agreement.csv"
for r in csv.DictReader(agr.open()):
    add(f"fase03.piloto.kappa_w_vs_adi_sonnet.{r['calificador']}", float(r["kappa_w_vs_adi_sonnet"]),
        "scripts/03d_agreement.py", agr)
    add(f"fase03.piloto.sesgo_nivel_vs_adi_sonnet.{r['calificador']}", float(r["sesgo_nivel_vs_adi_sonnet"]),
        "scripts/03d_agreement.py", agr)

summ = P / "rating_pilot_summary.json"
s = json.loads(summ.read_text())
add("fase03.piloto.alpha_ordinal_panel_nuevo", s["alpha_ordinal_panel_nuevo"], "scripts/03d_agreement.py", summ)
for k, v in s["alpha_ordinal_dejando_uno_fuera"].items():
    add(f"fase03.piloto.alpha_ordinal_sin.{k}", v, "scripts/03d_agreement.py", summ)
add("fase03.piloto.qwen_tareas_nivel0", s["distribucion_niveles"]["qwen"].get("0", 0), "scripts/03d_agreement.py", summ)

esc = P / "scale_estimate.json"
e = json.loads(esc.read_text())
for alcance in ("completa", "submuestra_3000"):
    for cal, d in e["recalificacion"][alcance].items():
        add(f"fase03.escala.{alcance}.{cal}.horas", d["horas_secuenciales"], "scripts/03f_scale_estimate.py", esc)

viejas = [l for l in CLAIMS.read_text().splitlines()
          if l.strip() and not json.loads(l)["id"].startswith(("fase03.piloto.", "fase03.escala."))]
CLAIMS.write_text("\n".join(viejas + [json.dumps(c, ensure_ascii=False) for c in nuevas]) + "\n")
print(f"{len(nuevas)} cifras registradas (commit {commit})")
