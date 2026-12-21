# Decisiones registradas (extracto para el depósito)

Extracto de las líneas de decisión PA-*, PN-*, P04-* y N3 del registro de decisiones del estudio, sin nombres. El modo oficial de analysis/wd_run.py comprueba que cada decisión pasada por línea de comandos conste aquí con el formato '**PA-3** ... pa3=sorteo'.

- **P04-1, consenso con 2 calificadores** (paneles que dejan uno fuera, o un calificador que no supera el test–retest): nivel = mínimo de los dos; share y minutos = mediana de los dos. Opciones de `scripts/04a_consensus.py`: `--regla-par min --regla-par-continuas mediana`. El preregistro no fija esta regla; se anota en `docs/deviations.md`.
- **P04-2, criterio de correlación de rangos de D_o ≥ 0,90:** se usa el mínimo de los tres pares entre los paneles de 2 calificadores que dejan uno fuera, con D_o en ISCO-4 e incluyendo los valores imputados. Las demás combinaciones que emite el código se reportan como informativas.
- **P04-3, calificación faltante o inválida después de los reintentos:** se detiene el cálculo del consenso y se vuelve a calificar la tarea.
- **P04-4, minutos y share para los terciles de la muestra de agentes (03b):** se usan los del consenso nuevo, con `--columnas nivel+minutos+share` en `scripts/04b_agent_sample_new_consensus.py`.
- **P04-5, versión de Ollama (G2b-8):** se aplica G2b-8. Se comparan las 50 tareas del piloto calificadas con Ollama 0.40.19 (`outputs/api_raw/ratings/gemma/`, 14 dic 2026) con las mismas 50 calificadas con Ollama 0.40.22 (`outputs/api_raw/ratings/gemma_ollama04022/`, 15 dic 2026), y se reporta κ entre versiones. Comprobación del 18 dic 2026, 12:37 PM: las 50 tareas coinciden entre ambas carpetas y el campo `parsed` es idéntico en las 50; las 50 de la carpeta de la corrida completa registran Ollama 0.40.22 y el digest `6be2e2ba6843b9255820e2de2cbbe75cfdef0294ac7a531572e654d6e0eefe7d`. Si una reanudación en local usara otra versión de Ollama, se decide antes de reanudar.
- **P04-6, identidad de Sonnet del ADI:** se aceptan las calificaciones de Sonnet del ADI v2026.1 con `modelo="sonnet"`, el hash del archivo `data/raw/adi/release_v2026.1/ratings_sonnet.jsonl.gz` y la cita del ADI, y se declara que el archivo no registra el ID exacto del modelo ni la versión del CLI.
- **P04-7, brecha del test–retest:** cada retest se hace al menos 7 días después de la calificación correspondiente. El código mide la brecha y la marca. El retest de Sonnet cumple. Los retests de OpenAI y de Gemma se hacen cuando hayan pasado al menos 7 días desde que terminó su calificación completa.
- **PA-1** (PA-1 autoriza 04c ahora; 04d solo después de aplicar las correcciones H3 y H6 de la revisión de Fable, con salida limitada al panel y a los conteos de cobertura).
- **PA-2** pa2=esperar: el análisis oficial espera al test–retest de OpenAI y de Gemma, al menos 7 días después de cada calificación completa (P04-7).
- **PA-3** pa3=sorteo: en la capa 1 se extraen 3 calificadores por extracción y se toma la mediana de los 3, contando la multiplicidad de los repetidos.
- **PA-4** pa4=onet_soc: en la capa 1, las tareas se remuestrean dentro de la ocupación O*NET-SOC.
- **PA-5** pa5_dirichlet=por_soc; pa5_r=fija: la Dirichlet de la capa 2 se aplica por SOC entre sus ISCO, como en `w_soc_to_isco`; la r de OEWS (W2) queda fija y se declara.
- **PA-6** pa6=media_Mc: M (y E) de un grupo es la media de M_c; el cociente R_g ÷ E_g se reporta como informativo.
- **PA-7** pa7_criterio=puntual; pa7_grupos=cuatro: la regla nula M ≥ 0,9 se evalúa con la estimación puntual en los cuatro grupos de ingreso, con el IC al lado.
- **PA-8** pa8=union: los grupos compuestos se calculan como la media sobre los países de la unión.
- **PA-9** pa9=excluir: un gran grupo sin ingreso se excluye de D y V con bandera, y se reporta el empleo cubierto.
- **PA-10** pa10=ponderada: en H1c, el salario medio del país es la media de W_{c,o} ponderada por empleo.
- **PA-11** pa11=estudentizado: Romano–Wolf con máx-|t| descendente, recentrado y estudentizado con la desviación del bootstrap.
- **PA-12** pa12=una_cada_vez: la descomposición de varianza activa una capa cada vez, y se reporta el resto no aditivo.
- **PA-13** pa13=ejes_y_nucleo: la curva de especificaciones varía un eje cada vez desde S0 y añade el cruce del núcleo d_t × s × regla salarial × κ × panel. Los ejes sin insumo se reportan como "no disponible". Según H2, en el modo oficial son obligatorios `adi`, las calificaciones Haiku del ADI y el costo fijo (G2-8); si ESCO o la informalidad nacional no llegan, se anota en `docs/deviations.md`.
- **PA-14** pa14=clase: en la sensibilidad v0, c_t es el costo por logro de la clase y la configuración elegida, con a_t y h_t de cada tarea.
- **PA-15** pa15=no_viables: con d_t "a_t sin umbral", las tareas por debajo de L2 se tratan como no viables.
- **PA-16** pa16=base: las tareas de la muestra de agentes conservan su clase base en las capas 3 y 1.
- **PA-17** pa17=promedio: la descomposición de H2b usa el promedio de ambos órdenes.
- **PA-18: PENDIENTE.** autor principal indicó el 18 dic 2026, 6:45 PM UTC-5, que dirá después cómo acceder a la GEIH. No se fija pa18.
- **PN-1** pn1=BLS: la equivalencia SOC–ISCO usa BLS, como dicen el preregistro §5 y G1-11. Se corre IBS una vez como prueba de 04c y se reporta la diferencia.
- **PN-2** pn2=comun: la capa 4 en H2a (48 países) y H3c (86 países) usa la submuestra del sorteo común de 90 países, para conservar la dependencia entre las 6 hipótesis.
- **PN-3** pn3=empleo_cercano: los asalariados a 2 dígitos se toman del año del empleo; si falta, del año propio más cercano dentro de ± 2 años, con bandera. Si un país no tiene serie, se decide después de ver los conteos de cobertura de 04d, y esa decisión se anota como desviación.
- **PN-4** pn4=mediana_simple: el corte entre delegabilidad alta y baja de la figura H4 es la mediana simple, que no depende del empleo; la mediana ponderada por empleo se reporta como panel de robustez.
- **PN-5** pn5=descargar_EES_TEES_SEX_OCU: se descarga `EES_TEES_SEX_OCU` con su fecha y su checksum. La sensibilidad a 1 dígito está preregistrada.
- **PN-6** pn6=respaldo_1_digito: si faltan horas a 2 dígitos, se usan las horas a 1 dígito del mismo país, con bandera; si tampoco hay, la sensibilidad por horas queda "no disponible" para ese país.
- **PN-7** pn7=excluir: en el panel de sensibilidad con las calificaciones de Haiku del ADI, las 3 tareas sin calificación válida (11229, 11234 y 19803) se excluyen y se renormalizan los pesos.
- **N3** n3=pa18_solo_con_nivel_b: `pa18` (argumento y línea en `docs/decisions.md`) se exige solo si se pasa `--nivel-b`. Sin `--nivel-b`, la ausencia de `pa18` no detiene la corrida. PA-18 sigue pendiente: autor principal indicará cómo acceder a la GEIH.
- **PN-3** pn3=empleo_cercano: la regla de año de PN-3 (`empleo_cercano`) se aplica igual a los asalariados a 1 dígito (`EES_TEES_SEX_OCU`, PN-5), con bandera `f_asal_anio`. Aceptado por Fable en la revisión 07. Anotación aprobada por autor principal.
- **PN-3, segunda parte** pn3=empleo_cercano: ningún país estricto carece de serie de asalariados. Se mantiene dato ausente de asalariados = 0; se añade al informe de 04d el faltante de asalariados no asignados a subgrupos por sexo (T, M, F); se registra una sensibilidad de H3 que completa por diferencia (total − otro sexo) cuando falta exactamente un sexo.
- **PA-2** pa2=correr_y_rehacer: sustituye a `pa2=esperar` del 18 dic 2026. El análisis oficial de Nivel A no espera al test–retest de OpenAI y de Gemma con brecha de al menos 7 días. Se usan los retests adelantados del 20 dic 2026 (`outputs/consensus/panel3_retests/`), declarados como desviación en `docs/deviations.md`. Esos retests no se repiten.

## 21 dic 2026, 12:42 PM (UTC-5): decisión del autor principal sobre la corrección de salarios y Madagascar
- **Exclusión de Madagascar:** se aplica después de validar la entrada, a S0 y a todas las especificaciones, sensibilidades y ejes de países.
- **Sensibilidad:** robustness_madagascar.csv reporta S0, Madagascar con el salario × 1.000 y Madagascar sin corregir.

## 21 dic 2026, 1:19 PM (UTC-5): decisión del autor principal sobre el alcance de la exclusión de Madagascar
- **Alcance:** Madagascar sigue fuera de S0 y de todas las especificaciones, sensibilidades y ejes, incluidos H2a, H3a y H3b.
