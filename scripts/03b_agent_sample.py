"""Fase 03, tarea 3. Clases de costo y muestra estratificada de tareas para agentes (D13, D15-O1). Solo metadatos de tareas:
no usa salarios, sexo ni informalidad, y no calcula ningún estimador de H1-H4.
Uso: .venv/bin/python -I scripts/03b_agent_sample.py
Entradas: ADI v2026.1 adi_tarea.csv (nivel de consenso, minutos), O*NET 30.2 'Tasks to DWAs' y 'DWA Reference'.
Salidas: data/processed/agent_task_classes.parquet (todas las tareas elegibles con su clase),
         data/processed/agent_sample.csv (1.200 tareas; columna en_300 marca la submuestra anidada de 300),
         outputs/tables/agent_sample_allocation.csv, outputs/tables/agent_sample_summary.json.
Diseño (G2-2, G2-4, G2-5 de Fable, 15 dic 2026):
  elegibles = consenso >= L2. Por defecto el del ADI v2026.1; con --consenso <parquet con task_id, nivel> se usa el consenso multiproveedor
              (G2-5: la muestra oficial se rehace con él, después de la recalificación; la de hoy solo sirve para la prueba de 5 tareas);
  tipo de actividad O*NET = categoría GWA de primer nivel 4.A.1-4.A.4 más frecuente entre los DWA de la tarea (empate -> menor código; sin DWA -> 'sin_dwa');
  clase (14) = las 12 de L2 (tercil de minutos x tipo de actividad) + L3_T1 + L3_T2T3 (en L3 no se separa el tipo de actividad: clases muy pequeñas);
  asignación = proporcional al número de tareas de la clase, con mínimo 12 en la de 300 y en la de 1.200 (o la clase entera si es menor); restos por mayor residuo;
  anidamiento = u ~ U(0,1) por tarea con semilla 20261214; en cada clase se toman las de menor u, así la de 300 está dentro de la de 1.200;
  instancias (G2b-2, sustituye el sorteo 50/50 de G2-4 y N8) = DOS por tarea, una por generador (Sonnet 5.5 y gpt-6.2-sol), en
              data/processed/agent_instances.csv (task_id, instancia, generador, en_300); 300 tareas x 2 instancias x 2 configuraciones = 1.200 ejecuciones.
"""
import json, sys, zipfile
import numpy as np, pandas as pd
SEED, N_BIG, N_SMALL, MIN_BIG, MIN_SMALL = 20261214, 1200, 300, 12, 12
GENS = ("claude-sonnet-5-5", "gpt-6.2-sol")
t = pd.read_csv("data/raw/adi/release_v2026.1/adi_tarea.csv")
z = zipfile.ZipFile("data/raw/onet/db_30_2_text.zip")
td = pd.read_csv(z.open("db_30_2_text/Tasks to DWAs.txt"), sep="\t"); dr = pd.read_csv(z.open("db_30_2_text/DWA Reference.txt"), sep="\t")
GWA = {"4.A.1": "informacion_entrada", "4.A.2": "procesos_mentales", "4.A.3": "produccion_trabajo", "4.A.4": "interaccion"}
td = td.merge(dr[["DWA ID", "Element ID"]], on="DWA ID", how="left"); td["gwa1"] = td["Element ID"].str[:5]
cnt = td.groupby(["Task ID", "gwa1"]).size().rename("n").reset_index().sort_values(["Task ID", "n", "gwa1"], ascending=[True, False, True])
tipo = cnt.drop_duplicates("Task ID").set_index("Task ID").gwa1.map(GWA)
if "--consenso" in sys.argv:
    C = pd.read_parquet(sys.argv[sys.argv.index("--consenso") + 1])[["task_id", "nivel"]]; t = t.drop(columns="nivel").merge(C, on="task_id")
E = t[t.nivel >= 2].copy(); E["nivel"] = E.nivel.astype(int)
E["tipo_actividad"] = E.task_id.map(tipo).fillna("sin_dwa")
q = E.minutos.quantile([1 / 3, 2 / 3]).values
E["tercil_min"] = np.select([E.minutos <= q[0], E.minutos <= q[1]], ["T1", "T2"], "T3")
E["clase"] = np.where(E.nivel == 2, "L2_" + E.tercil_min + "_" + E.tipo_actividad, np.where(E.tercil_min == "T1", "L3_T1", "L3_T2T3"))
E["u"] = np.random.default_rng(SEED).random(len(E))  # orden aleatorio fijo; E está ordenado por task_id
def asignar(sz, N, mn):
    base = np.minimum(sz, mn).astype(float); rest = N - base.sum(); extra = (sz - base).clip(lower=0)
    w = rest * extra / extra.sum(); a = base + np.floor(w); r = int(N - a.sum())
    a[(w - np.floor(w)).sort_values(ascending=False).index[:r]] += 1
    return np.minimum(a, sz).astype(int)
sz = E.clase.value_counts().sort_index()
A = pd.DataFrame({"tareas_elegibles": sz, "n_1200": asignar(sz, N_BIG, MIN_BIG), "n_300": asignar(sz, N_SMALL, MIN_SMALL)})
assert (A.n_300 <= A.n_1200).all() and A.n_1200.sum() == N_BIG and A.n_300.sum() == N_SMALL
E = E.sort_values(["clase", "u"]); E["rango"] = E.groupby("clase").cumcount()
E["en_1200"] = E.rango < E.clase.map(A.n_1200); E["en_300"] = E.rango < E.clase.map(A.n_300)
cols = ["task_id", "titulo", "texto", "nivel", "share", "minutos", "tipo_actividad", "tercil_min", "clase", "u"]
E[cols].to_parquet("data/processed/agent_task_classes.parquet", index=False)
S = E[E.en_1200].sort_values("u")[cols + ["en_300"]]; S.to_csv("data/processed/agent_sample.csv", index=False)
# G2b-2: dos instancias por tarea, una por generador
I = pd.DataFrame([{"task_id": int(r.task_id), "instancia": i + 1, "generador": g, "en_300": bool(r.en_300)} for r in S.itertuples() for i, g in enumerate(GENS)])
I.to_csv("data/processed/agent_instances.csv", index=False)
A.to_csv("outputs/tables/agent_sample_allocation.csv")
R = {"semilla": SEED, "elegibles": int(len(E)), "clases": int(len(A)), "cortes_minutos_terciles": [float(x) for x in q],
     "elegibles_por_nivel": E.nivel.value_counts().sort_index().to_dict(), "elegibles_por_tipo": E.tipo_actividad.value_counts().to_dict(),
     "muestra_1200_por_nivel": S.nivel.value_counts().sort_index().to_dict(), "muestra_300_por_nivel": S[S.en_300].nivel.value_counts().sort_index().to_dict(),
     "clases_con_menos_de_12_en_300": A.index[A.n_300 < 12].tolist(), "minimo_por_clase_300": int(A.n_300.min()),
     "instancias_300": int(I.en_300.sum()), "instancias_por_generador_300": I[I.en_300].generador.value_counts().to_dict(), "consenso": "multiproveedor" if "--consenso" in sys.argv else "ADI v2026.1", "anidada": bool(S[S.en_300].task_id.isin(S.task_id).all())}
R = json.loads(json.dumps(R, default=int)); json.dump(R, open("outputs/tables/agent_sample_summary.json", "w"), indent=1, ensure_ascii=False)
print(A.to_string()); print(json.dumps(R, ensure_ascii=False))
