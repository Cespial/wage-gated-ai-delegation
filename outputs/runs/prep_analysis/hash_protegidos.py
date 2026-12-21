"""SHA-256 de los archivos protegidos (solo lectura). Uso: .venv/bin/python -I outputs/runs/prep_analysis/hash_protegidos.py SALIDA.txt
No abre calificaciones: de ellas solo se registra el número de archivos y la última modificación (la de Gemma sigue en curso)."""
import hashlib, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FILES = ["docs/prereg.md", "docs/decisions.md", "docs/deviations.md", "scripts/claude_batch.sh", "analysis/cost_model.py", "analysis/test_cost_model.py",
         "scripts/03b_agent_sample.py", "scripts/03c_rate.py", "scripts/03d_agreement.py", "scripts/04a_consensus.py", "scripts/04b_agent_sample_new_consensus.py",
         "data/processed/agent_sample.csv", "data/processed/agent_instances.csv", "data/processed/agent_task_classes.parquet",
         "outputs/tables/agent_sample_allocation.csv", "outputs/tables/agent_sample_summary.json", "outputs/claims.jsonl"]
DIRS = ["outputs/sdi", "outputs/drafts/osf", "outputs/drafts/osf_final_anon", "outputs/prompts_local"]
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def lista():
    out = [(f, sha(os.path.join(ROOT, f)) if os.path.exists(os.path.join(ROOT, f)) else "AUSENTE") for f in FILES]
    for d in DIRS:
        if not os.path.isdir(os.path.join(ROOT, d)): out.append((d, "AUSENTE")); continue
        for b, _, fs in os.walk(os.path.join(ROOT, d)):
            for x in fs: p = os.path.join(b, x); out.append((os.path.relpath(p, ROOT), sha(p)))
    return sorted(out)
if __name__ == "__main__":
    L = lista()
    with open(sys.argv[1], "w") as fh: fh.writelines(f"{h}  {f}\n" for f, h in L)
    print(len(L), "entradas;", [f for f, h in L if h == "AUSENTE"])
