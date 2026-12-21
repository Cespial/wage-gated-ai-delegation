"""Fase 04. Muestra de agentes G2-5 con el consenso nuevo. Plan: outputs/runs/prep_consensus/04_plan_fable.md §2. Solo metadatos de tareas.
Uso: .venv/bin/python -I scripts/04b_agent_sample_new_consensus.py --consenso DIR/consensus_3raters.parquet --columnas {nivel,nivel+minutos+share} --out-dir DIR [--modo-prueba]
Ejecuta scripts/03b_agent_sample.py LITERAL (--consenso) dentro de <out-dir>/sandbox, un árbol de trabajo aislado: sus rutas relativas no tocan data/processed ni outputs/tables.
--columnas (P04-4, obligatorio, sin valor por defecto): con 'nivel', 03b conserva share y minutos del ADI (Haiku+Sonnet); con 'nivel+minutos+share', la copia de
adi_tarea.csv del sandbox lleva también los del consenso nuevo, de los que salen los terciles.
Guardas: consenso con run_manifest y hash que coincide, 18.796 tareas, n_calificadores = 3; una corrida de prueba solo con --modo-prueba y bajo outputs/runs/prep_consensus/.
Comprueba los invariantes del diseño, corre 03b dos veces (determinismo) y verifica que los cinco archivos oficiales no cambian.
Salidas: agent_{sample,instances}_newconsensus.csv, agent_task_classes_newconsensus.parquet, agent_sample_{allocation.csv,summary.json} con sufijo _newconsensus y
run_manifest_04b.json. Pasarlas a los nombres oficiales es un paso aparte, después de la puerta.
"""
import sys; sys.dont_write_bytecode = True
import argparse, csv, datetime, importlib.util, json, os, shutil, subprocess
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location("c04a", f"{ROOT}/scripts/04a_consensus.py"); A4 = importlib.util.module_from_spec(_s); _s.loader.exec_module(A4)
S03B, ADI = f"{ROOT}/scripts/03b_agent_sample.py", "data/raw/adi/release_v2026.1/adi_tarea.csv"
SEED, GENS = 20261214, {"claude-sonnet-5-5", "gpt-6.2-sol"}
ARCH = {"data/processed/agent_sample.csv": "agent_sample_newconsensus.csv", "data/processed/agent_instances.csv": "agent_instances_newconsensus.csv",
        "data/processed/agent_task_classes.parquet": "agent_task_classes_newconsensus.parquet", "outputs/tables/agent_sample_allocation.csv": "agent_sample_allocation_newconsensus.csv",
        "outputs/tables/agent_sample_summary.json": "agent_sample_summary_newconsensus.json"}

def oficiales(): return {k: A4.sha_archivo(f"{ROOT}/{k}") if os.path.exists(f"{ROOT}/{k}") else None for k in ARCH}

def cargar_consenso(f, modo_prueba):
    """Lee y comprueba el consenso frente a su run_manifest (en la misma carpeta)."""
    base, dirc = os.path.basename(f), os.path.dirname(f); m = next((x for x in (f"{dirc}/run_manifest.json", f"{dirc}/run_manifest_PRUEBA.json") if os.path.exists(x)), None)
    if not os.path.exists(f) or m is None: raise A4.Rechazo("falta el consenso o su run_manifest.json")
    try: M = json.load(open(m)); C = pd.read_parquet(f)
    except Exception as ex: raise A4.Rechazo(f"consenso o manifiesto ilegible: {ex}")
    if not isinstance(M, dict) or (M.get("salidas_sha256") or {}).get(base) != A4.sha_archivo(f): raise A4.Rechazo("el hash del consenso no coincide con run_manifest")
    es_prueba = bool(M.get(A4.MARCA) or M.get("modo_prueba") or A4.MARCA in C.columns or "PRUEBA" in base or "PRUEBA" in os.path.basename(m))
    if es_prueba and not modo_prueba: raise A4.Rechazo(f"el consenso es de prueba ({A4.MARCA})")
    falta = {"task_id", "nivel", "share", "minutos", "n_calificadores"} - set(C.columns)
    if falta: raise A4.Rechazo(f"faltan columnas {sorted(falta)}")
    ids = pd.read_csv(f"{ROOT}/{ADI}", usecols=["task_id"]).task_id
    if len(C) != len(ids) or C.task_id.duplicated().any() or set(C.task_id) != set(ids): raise A4.Rechazo(f"el consenso debe tener exactamente las {len(ids)} tareas del ADI; tiene {len(C)}")
    if not (C.n_calificadores == 3).all(): raise A4.Rechazo(f"{int((C.n_calificadores != 3).sum())} tareas con n_calificadores distinto de 3 (P04-1 y P04-3 pendientes)")
    if not C.nivel.isin([0, 1, 2, 3]).all() or not C.share.between(0, 100).all() or not (np.isfinite(C.minutos) & (C.minutos >= 0)).all(): raise A4.Rechazo("nivel, share o minutos fuera de rango o faltantes")
    return C, M

def correr_03b(sb, cons, C, columnas):
    """Arma el árbol aislado en `sb`, corre 03b literal y devuelve los SHA de sus cinco salidas."""
    for d in ("data/raw/adi/release_v2026.1", "data/processed", "outputs/tables"): os.makedirs(f"{sb}/{d}")
    os.symlink(f"{ROOT}/data/raw/onet", f"{sb}/data/raw/onet")
    if columnas == "nivel": shutil.copyfile(f"{ROOT}/{ADI}", f"{sb}/{ADI}")
    else:   # mismo orden de filas y textos; solo cambian nivel, share y minutos
        V = {int(r.task_id): {"nivel": repr(float(r.nivel)), "share": repr(float(r.share)), "minutos": repr(float(r.minutos))} for r in C.itertuples()}
        with open(f"{ROOT}/{ADI}", newline="") as fi, open(f"{sb}/{ADI}", "w", newline="") as fo:
            rd = csv.DictReader(fi); wr = csv.DictWriter(fo, rd.fieldnames, lineterminator="\n"); wr.writeheader()
            for r in rd: wr.writerow({**r, **V[int(r["task_id"])]})
    p = subprocess.run([sys.executable, "-I", S03B, "--consenso", cons], cwd=sb, capture_output=True, text=True)
    if p.returncode: raise RuntimeError(f"03b terminó con {p.returncode}: {p.stderr[-1500:]}")
    return {k: A4.sha_archivo(f"{sb}/{k}") for k in ARCH}

def invariantes(sb, C, columnas):
    S, I = pd.read_csv(f"{sb}/data/processed/agent_sample.csv"), pd.read_csv(f"{sb}/data/processed/agent_instances.csv")
    K = pd.read_parquet(f"{sb}/data/processed/agent_task_classes.parquet"); A = pd.read_csv(f"{sb}/outputs/tables/agent_sample_allocation.csv", index_col="clase")
    R = json.load(open(f"{sb}/outputs/tables/agent_sample_summary.json")); c = C.set_index("task_id"); s3 = S[S.en_300]; tam = K.clase.value_counts()
    igual = lambda col: bool(np.allclose(K[col].to_numpy(float), c[col].reindex(K.task_id).to_numpy(float)))
    umax = s3.groupby("clase").u.max(); umin = S[~S.en_300].groupby("clase").u.min().reindex(umax.index).fillna(np.inf)
    ins = I.groupby("task_id").agg(n=("generador", "size"), g=("generador", lambda x: set(x) == GENS), k=("instancia", lambda x: sorted(x) == [1, 2]))
    return {"14_clases": len(A) == 14 and set(A.index) == set(K.clase), "suma_1200": len(S) == 1200 == A.n_1200.sum() and S.task_id.is_unique, "suma_300": len(s3) == 300 == A.n_300.sum(),
            "asignacion_respetada": bool((S.clase.value_counts().reindex(A.index) == A.n_1200).all() and (s3.clase.value_counts().reindex(A.index) == A.n_300).all()),
            "minimo_12_o_clase_entera": bool((A.n_300 >= np.minimum(12, tam.reindex(A.index))).all() and (A.n_1200 >= np.minimum(12, tam.reindex(A.index))).all()),
            # 300 dentro de 1.200 por clase: las de menor u de la clase
            "anidada_por_u": bool((umax <= umin).all()),
            "semilla": R["semilla"] == SEED, "consenso_multiproveedor": R["consenso"] == "multiproveedor",
            "dos_instancias_por_tarea": bool(len(I) == 2400 and set(ins.index) == set(S.task_id) and (ins.n == 2).all() and ins.g.all() and ins.k.all()),
            "elegibles_son_L2_o_mas": set(K.task_id) == set(C.task_id[C.nivel >= 2]), "nivel_del_consenso": igual("nivel"),
            **({"share_y_minutos_del_consenso": igual("share") and igual("minutos")} if columnas != "nivel" else {})}

def marcar(src, dst):
    """Copia una salida de 03b añadiendo la marca de prueba."""
    if src.endswith(".json"): A4.escribir(dst, {A4.MARCA: True, **json.load(open(src))})
    else: A4.escribir(dst, (pd.read_parquet(src) if src.endswith(".parquet") else pd.read_csv(src)).assign(**{A4.MARCA: True}))

def main(argv=None):
    p = argparse.ArgumentParser(description="Muestra de agentes con el consenso nuevo", allow_abbrev=False)
    p.add_argument("--consenso", required=True); p.add_argument("--columnas", required=True, choices=["nivel", "nivel+minutos+share"], help="P04-4, pendiente")
    p.add_argument("--out-dir", required=True); p.add_argument("--modo-prueba", action="store_true"); a = p.parse_args(argv)
    cons = os.path.realpath(A4.ruta(a.consenso)); nom = lambda x: A4.nombre(x, a.modo_prueba)
    try:
        out = A4.comprobar_out_dir(a.out_dir, a.modo_prueba)
        if any(A4.bajo(out, os.path.join(os.path.realpath(ROOT), d)) for d in ("data/processed", "outputs/tables")): raise A4.Rechazo("--out-dir no puede ser data/processed ni outputs/tables")
        ya = [x for x in [nom(v) for v in ARCH.values()] + [nom("run_manifest_04b.json"), "sandbox", "sandbox2"] if os.path.lexists(f"{out}/{x}")]
        if ya: raise A4.Rechazo(f"--out-dir ya contiene {ya}: no se sobrescribe; use otra carpeta")
        C, M = cargar_consenso(cons, a.modo_prueba)
    except (A4.Rechazo, OSError) as ex:
        print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    antes = oficiales(); os.makedirs(out, exist_ok=True); sb, sb2 = f"{out}/sandbox", f"{out}/sandbox2"
    try:
        h1, h2 = correr_03b(sb, cons, C, a.columnas), correr_03b(sb2, cons, C, a.columnas)
        chk = {**invariantes(sb, C, a.columnas), "determinista": h1 == h2, "oficiales_intactos": oficiales() == antes}; malos = [k for k, v in chk.items() if not v]
        if malos: print(f"COMPROBACIÓN FALLIDA: {malos}; no se escribe la muestra", file=sys.stderr); return 2
        hs = {}
        for k, v in ARCH.items():
            f = f"{out}/{nom(v)}"
            if a.modo_prueba: marcar(f"{sb}/{k}", f)
            else: shutil.copyfile(f"{sb}/{k}", f)
            hs[nom(v)] = A4.sha_archivo(f)
        A4.escribir(f"{out}/{nom('run_manifest_04b.json')}", {**({A4.MARCA: True} if a.modo_prueba else {}), "script": "scripts/04b_agent_sample_new_consensus.py", "modo_prueba": a.modo_prueba,
                    "argumentos": vars(a), "comprobaciones": {k: bool(v) for k, v in chk.items()}, "commit": A4.commit(), "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
                    "entradas_sha256": {"consenso": A4.sha_archivo(cons), "adi_tarea_original": A4.sha_archivo(f"{ROOT}/{ADI}"), "adi_tarea_sandbox": A4.sha_archivo(f"{sb}/{ADI}"),
                                        "script_03b": A4.sha_archivo(S03B), "script_04b": A4.sha_archivo(os.path.abspath(__file__))},
                    "salidas_03b_sha256": h1, "salidas_sha256": hs, "oficiales_sha256": antes, "consenso_manifiesto": {k: M.get(k) for k in ("commit", "fecha", "etiqueta", "pendientes")}})
    finally:
        for d in (sb, sb2): shutil.rmtree(d, ignore_errors=True)   # el enlace a onet se borra como enlace; no se sigue
    print(f"{A4.MARCA + ': ' if a.modo_prueba else ''}{len(chk)} comprobaciones correctas; escrito en {out}"); return 0

if __name__ == "__main__":
    sys.exit(main())
