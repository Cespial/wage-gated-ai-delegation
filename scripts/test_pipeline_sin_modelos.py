"""Pruebas del bloque C de G2b SIN llamar a ningún modelo (subprocess y llamadas sustituidos por dobles). Uso, desde la raíz del repositorio:
  .venv/bin/python -I scripts/test_pipeline_sin_modelos.py
Comprueba: (1) un is_error simulado (límite de uso) no crea run_*.json; (2) un archivo con {"a":{"b":1}} llega intacto al juez; (3) agotar los 30 min
es fallo escrito y no detiene el script; (4) juez o estimador sin JSON válido no escriben archivo; (5) Codex sin texto y con evento de límite por
stdout no deja tarea escrita; (6) corte tras 3 tareas seguidas con límite; (7) el tope de llamadas detiene la corrida.
"""
import importlib.util, json, os, subprocess, sys, tempfile, time, types
import pandas as pd
TMP = tempfile.mkdtemp(prefix="np_test_")
os.environ["NP_CLAUDE_ACCOUNTS"] = f"{TMP}/acc1:{TMP}/acc2"; os.environ["NP_LEDGER_DIR"] = f"{TMP}/ledger"
sys.argv = ["03e", "--out", f"{TMP}/out"]
spec = importlib.util.spec_from_file_location("e03", "scripts/03e_agent_smoke.py"); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
R = E.R; R.time.sleep = lambda s: None   # sin esperas ante límites
n = 0
def ok(c, msg):
    global n; assert c, msg; n += 1; print("ok", n, msg)

row = types.SimpleNamespace(task_id=99999, titulo="Clerk", texto="Do a thing", minutos=30, clase="X", nivel=2, share=50)
inst = {"files": [{"name": "data.json", "content": '{"a":{"b":1}}'}], "instructions": "Copy data.json to out.json", "deliverable": "out.json",
        "checklist": [{"check": "out.json equals data.json", "essential": True}, {"check": "no extra text", "essential": False}]}
GM = "claude-sonnet-5-5"; D = f"{E.OUT}/{row.task_id}/{GM}"

def fake_run_factory(stdout, raise_timeout=False, write=None):
    def fake_run(cmd, input=None, capture_output=True, text=True, env=None, cwd=None, timeout=None):
        if write: open(os.path.join(cwd, write[0]), "w").write(write[1])
        if raise_timeout: raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    return fake_run

# (1) is_error simulado en todas las cuentas -> InfraError y ningún run_*.json
lim = json.dumps({"type": "result", "is_error": True, "subtype": "error", "result": "Claude AI usage limit reached", "usage": None})
E.subprocess.run = fake_run_factory(lim)
try: E.run_agent(row, GM, inst, "claude-haiku-5-5", 1); raised = False
except E.InfraError: raised = True
ok(raised and not os.path.exists(f"{D}/run_claude-haiku-5-5_r1.json"), "is_error simulado no crea run_*.json")

# (2) ejecución válida: el agente escribe out.json con JSON anidado; el juez debe recibirlo intacto
good = json.dumps({"type": "result", "is_error": False, "result": "DONE", "usage": {"input_tokens": 1, "output_tokens": 1}, "total_cost_usd": 0.001, "num_turns": 2})
E.subprocess.run = fake_run_factory(good, write=("out.json", '{"a":{"b":1}}'))
run = E.run_agent(row, GM, inst, "claude-haiku-5-5", 1)
ok(os.path.exists(f"{D}/run_claude-haiku-5-5_r1.json") and run["deliverable_written"], "ejecución válida se escribe")
seen = {}
def fake_codex(model, prompt):
    seen["prompt"] = prompt; return json.dumps({"checks": [True, False], "accept": True, "reason": "ok"}), {"seconds": 0.1}
R.call_codex = fake_codex
j = E.judge(row, GM, inst, run, "claude-haiku-5-5", 1)
ok(seen["prompt"].count('{"a":{"b":1}}') == 2, "el JSON anidado llega intacto al juez (archivo de entrada y entregable)")
ok('{"checks"' in seen["prompt"] and "{{" not in seen["prompt"], "las llaves dobles de la plantilla del juez quedan simples")
ok(j["success_v0"] is True and j["success_accept"] is True, "éxito: esencial cumplida + accept")

# (3) TimeoutExpired del agente: fallo escrito, el script sigue, el juez no se llama
E.subprocess.run = fake_run_factory("", raise_timeout=True)
seen.clear(); r3 = E.run_agent(row, GM, inst, "claude-sonnet-5-5", 1); j3 = E.judge(row, GM, inst, r3, "claude-sonnet-5-5", 1)
ok(r3["timeout"] and j3["success_v0"] is False and j3["sin_juez"] == "timeout" and "prompt" not in seen, "30 min agotados = fallo escrito, sin juez")

# (4) juez sin JSON válido -> InfraError y sin archivo; estimador sin minutos -> sin archivo
R.call_codex = lambda m, p: ("not json", {"seconds": 0.1})
os.makedirs(f"{D}/ws_claude-opus-x_r1", exist_ok=True); open(f"{D}/ws_claude-opus-x_r1/out.json", "w").write("{}")
run_b = dict(run)
try: E.judge(row, GM, inst, run_b, "claude-opus-x", 1); raised = False
except E.InfraError: raised = True
ok(raised and not os.path.exists(f"{D}/judge_claude-opus-x_r1.json"), "juez inválido no escribe archivo")
h = E.estimate_hinst(row, GM, inst, "openai")
ok(h["minutes"] is None and not os.path.exists(f"{D}/hinst_openai.json"), "estimador inválido no escribe archivo")
seen.clear()
R.call_codex = lambda m, p: (seen.setdefault("p", p), ('{"minutes": 42, "reason": "x"}', {"seconds": 0.1}))[1]
h = E.estimate_hinst(row, GM, inst, "openai")
ok(h["minutes"] == 42 and os.path.exists(f"{D}/hinst_openai.json") and "without any AI assistant" in seen["p"], "estimador v2 válido se escribe")

# (5) Codex: sin texto del modelo y evento de límite por stdout -> RuntimeError detectable como límite
spec_c = importlib.util.spec_from_file_location("r03", "scripts/03c_rate.py"); C = importlib.util.module_from_spec(spec_c); spec_c.loader.exec_module(C)
C.time.sleep = lambda s: None
ev = "\n".join([json.dumps({"type": "thread.started"}), json.dumps({"type": "error", "message": "You've hit your usage limit. Try again later."}),
                json.dumps({"type": "turn.failed", "error": {"message": "usage limit"}})])
C.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=ev, stderr="")
try: C.call_codex("gpt-6.2-sol", "x"); msg = ""
except RuntimeError as ex: msg = str(ex)
ok("usage limit" in msg and C.is_limit({"error": msg}), "límite por evento JSON de stdout (rc=0) se detecta")

# (6) rate_one: tareas cortadas por límite no se escriben; tras 3 seguidas, la corrida para y no llama más
out = f"{TMP}/ratings"; os.makedirs(out)
T = pd.DataFrame({"task_id": [1, 2, 3, 4, 5], "titulo": ["t"] * 5, "texto": ["x"] * 5}).set_index("task_id")
calls = {"n": 0}
def fn_lim(model, prompt): calls["n"] += 1; return C.call_codex(model, prompt)
res = [C.rate_one(t, T, "openai", C.RATERS["openai"], {}, fn_lim, out) for t in T.index]
ok(not any(os.path.exists(f"{out}/{t}.json") for t in T.index), "ninguna tarea cortada por límite queda escrita")
ok(C._corte["stop"].is_set() and calls["n"] == 9 and res[3].get("corte") and res[4].get("corte"), "corte tras 3 tareas seguidas con límite (9 intentos, 2 pendientes sin llamar)")
ok(sum(1 for _ in open(f"{out}/_limits.jsonl")) == 3, "los 3 cortes quedan en _limits.jsonl")
ok(sum(1 for _ in open(f"{TMP}/ledger/codex.jsonl")) >= 10, "todos los intentos cuentan en el registro de llamadas")

# (7) tope de llamadas: con el tope alcanzado no se lanza ninguna llamada
C._corte["stop"].clear(); C._corte["seguidas"] = 0; C.CAPS["codex"] = C._ledger_n["codex"]
try: C.call_codex("gpt-6.2-sol", "x"); capped = False
except C.CapReached: capped = True
ok(capped, "CapReached al llegar al tope de D19")
r7 = C.rate_one(6, pd.DataFrame({"titulo": ["t"], "texto": ["x"]}, index=[6]), "openai", C.RATERS["openai"], {}, C.call_codex, out)
ok(r7.get("corte") and not os.path.exists(f"{out}/6.json") and C._corte["stop"].is_set(), "rate_one para la corrida con el tope alcanzado")

# fill(): marcadores ausentes se conservan y el valor insertado no se re-examina
ok(E.fill("{x} {{y}} {z}", x="{z}}") == "{z}} {y} {z}", "fill en una sola pasada")
print(f"OK: {n} pruebas sin modelos")
