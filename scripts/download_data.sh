#!/usr/bin/env bash
# download_data.sh — descarga los datasets PÚBLICOS de la fase 1 del artículo "Technically delegable, economically viable?".
# Uso:
#   ./scripts/download_data.sh                  # conjunto por defecto (ADI/O*NET/AEI se reutilizan si están enlazados)
#   ./scripts/download_data.sh --list           # lista los items
#   ./scripts/download_data.sh --only ilostat_a # solo un item
#   ./scripts/download_data.sh --verify         # solo verifica checksums contra data/raw/SHA256_MANIFEST.txt
#   ./scripts/download_data.sh --with-quarterly --with-onet31 --with-oews --with-aei-big --with-gdpval --with-indeed   # opcionales (o --with-all)
#   ./scripts/download_data.sh --refresh        # nuevas instantáneas fechadas de ILOSTAT/WDI/precios (no borra las anteriores)
#   ./scripts/download_data.sh --force          # re-descarga archivos fijos aunque existan
# Reglas: idempotente; archivos fijos (ADI, O*NET, AEI, BLS) se verifican contra el manifiesto y FALLAN si cambian;
# fuentes vivas (ILOSTAT, WDI, precios) se guardan como instantánea con fecha en el nombre y su hash entra al manifiesto.
# Fuentes de acceso manual (ESCO, IPUMS, GLD, GEIH, encuestas nacionales): ver docs/datasets.md.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="data/raw"; MAN="$RAW/SHA256_MANIFEST.txt"; SRC="$RAW/SOURCES.tsv"
UA="${WD_UA:-Mozilla/5.0 (academic research)}"
FORCE=0; REFRESH=0; VERIFY=0; LIST=0; ONLY=""
W_Q=0; W_O31=0; W_OEWS=0; W_AEIB=0; W_GDP=0; W_IND=0
while [ $# -gt 0 ]; do case "$1" in
  --force) FORCE=1;; --refresh) REFRESH=1;; --verify) VERIFY=1;; --list) LIST=1;;
  --with-quarterly) W_Q=1;; --with-onet31) W_O31=1;; --with-oews) W_OEWS=1;; --with-aei-big) W_AEIB=1;; --with-gdpval) W_GDP=1;; --with-indeed) W_IND=1;;
  --with-all) W_Q=1; W_O31=1; W_OEWS=1; W_AEIB=1; W_GDP=1; W_IND=1;;
  --only) ONLY="$2"; shift;; -h|--help) sed -n '2,14p' "$0"; exit 0;; *) echo "arg desconocido: $1"; exit 2;; esac; shift; done

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
md5f()   { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }
mkdir -p "$RAW"; touch "$MAN" "$SRC"

if [ "$VERIFY" = 1 ]; then
  echo "Verificando $MAN"; fail=0
  while read -r h p; do [ -z "$h" ] && continue
    if [ ! -f "$p" ]; then echo "FALTA   $p"; fail=1; continue; fi
    if [ "$(sha256 "$p")" = "$h" ]; then echo "OK      $p"; else echo "DIFIERE $p"; fail=1; fi
  done < "$MAN"; exit $fail
fi

ITEMS="adi_zenodo adi_github_release adi_rubric onet30_2 aei_small aei_2026_06_docs bls_isco_soc ilostat_dic ilostat_a wdi price_snapshots"
[ "$W_O31" = 1 ] && ITEMS="$ITEMS onet31"
[ "$W_OEWS" = 1 ] && ITEMS="$ITEMS oews_may2025"
[ "$W_AEIB" = 1 ] && ITEMS="$ITEMS aei_big"
[ "$W_Q" = 1 ] && ITEMS="$ITEMS ilostat_q"
[ "$W_GDP" = 1 ] && ITEMS="$ITEMS gdpval"
[ "$W_IND" = 1 ] && ITEMS="$ITEMS indeed"
if [ "$LIST" = 1 ]; then echo $ITEMS; exit 0; fi
want() { [ -z "$ONLY" ] && return 0; [ "$ONLY" = "$1" ]; }
opt() { [ "$2" = 1 ] && want "$1" && return 0; [ "$ONLY" = "$1" ]; }
FAILED=""

record() { # NAME URL DEST LICENSE  (registra hash; falla si un archivo fijo cambió)
  local name="$1" url="$2" dest="$3" lic="$4" h prev
  h="$(sha256 "$dest")"
  prev="$(awk -v p="$dest" '$2==p{print $1}' "$MAN" | head -1)"
  if [ -z "$prev" ]; then
    echo "$h  $dest" >> "$MAN"
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$url" "$dest" "$lic" "$(date -u +%FT%TZ)" >> "$SRC"
  elif [ "$prev" != "$h" ]; then
    echo "ERROR: $dest cambió respecto al manifiesto (fuente actualizada). Revisa; no se sobrescribe el manifiesto."; exit 1
  fi
}
# fetch NAME URL DEST LICENSE [md5:<hex> | sha256:<hex>]   — archivo FIJO
fetch() {
  local name="$1" url="$2" dest="$3" lic="$4" exp="${5:-}"
  mkdir -p "$(dirname "$dest")"
  if [ -s "$dest" ] && [ "$FORCE" = 0 ]; then echo "= ya existe: $dest"
  else echo "↓ $name  $url"; curl -fsSL --retry 3 --retry-delay 3 -A "$UA" -o "$dest.part" "$url"; mv "$dest.part" "$dest"; fi
  case "$exp" in
    md5:*)    [ "$(md5f "$dest")" = "${exp#md5:}" ] || { echo "ERROR md5 distinto en $dest"; exit 1; };;
    sha256:*) [ "$(sha256 "$dest")" = "${exp#sha256:}" ] || { echo "ERROR sha256 distinto en $dest"; exit 1; };;
  esac
  record "$name" "$url" "$dest" "$lic"
}
# snap NAME URL DIR EXT LICENSE   — fuente VIVA: instantánea con fecha; un fallo se avisa y se sigue
snap() {
  local name="$1" url="$2" dir="$3" ext="$4" lic="$5" existing dest
  mkdir -p "$dir"
  existing="$(ls "$dir"/"${name}"_????-??-??"$ext" 2>/dev/null | head -1 || true)"
  if [ -n "$existing" ] && [ "$REFRESH" = 0 ] && [ "$FORCE" = 0 ]; then echo "= instantánea existente: $existing"; record "$name" "$url" "$existing" "$lic"; return 0; fi
  dest="$dir/${name}_$(date +%F)$ext"
  echo "↓ $name  $url"
  if ! curl -fsSL --retry 3 --retry-delay 3 -A "$UA" -o "$dest.part" "$url"; then echo "  ! FALLÓ: $name"; rm -f "$dest.part"; FAILED="$FAILED $name"; return 0; fi
  case "$ext" in *.gz) gzip -t "$dest.part" 2>/dev/null || { echo "  ! no es gzip válido: $name"; rm -f "$dest.part"; FAILED="$FAILED $name"; return 0; };; esac
  case "$ext" in *.zip) unzip -tq "$dest.part" >/dev/null 2>&1 || { echo "  ! zip inválido: $name"; rm -f "$dest.part"; FAILED="$FAILED $name"; return 0; };; esac
  mv "$dest.part" "$dest"; record "$name" "$url" "$dest" "$lic"
}

# 1) ADI v2026.1 — archivo canónico en Zenodo (md5 publicado por Zenodo).
if want adi_zenodo; then
  fetch adi_zenodo "https://zenodo.org/api/records/23552918/files/Cespial/delegation-divide-v2026.1.zip/content" \
    "$RAW/adi/delegation-divide-v2026.1.zip" "ver registro Zenodo 23552918 (datos CC-BY-4.0 según el registro Zenodo)" "md5:8a0c9f60faac841beaff6231e1b44f81"
  if [ ! -d "$RAW/adi/zenodo" ]; then mkdir -p "$RAW/adi/zenodo"; unzip -q "$RAW/adi/delegation-divide-v2026.1.zip" -d "$RAW/adi/zenodo"; fi
fi
# 2) ADI tablas de release (GitHub), verificadas con el SHA256SUMS de los autores
if want adi_github_release; then
  # Copia del depósito: las tablas de release se toman del archivo de Zenodo ya descargado y descomprimido
  # (idénticas byte a byte a las publicadas; los SHA-256 coinciden con el manifiesto de la corrida).
  Z="$(ls -d "$RAW"/adi/zenodo/*delegation-divide-* | head -1)/release/v2026.1"; D="$RAW/adi/release_v2026.1"
  mkdir -p "$D"
  for f in SHA256SUMS adi_isco.csv adi_pais.csv adi_tarea.csv adi_tarea.parquet adi_isco.parquet adi_pais.parquet DATA_DICTIONARY.md claims.jsonl ratings_sonnet.jsonl.gz ratings_haiku.jsonl.gz; do
    cp "$Z/$f" "$D/$f"
  done
  (cd "$D" && awk '{print}' SHA256SUMS >/dev/null)
fi
# 3) Rúbrica congelada y su hash publicado
if want adi_rubric; then
  # Copia del depósito: la rúbrica y su hash se toman del archivo de Zenodo ya descomprimido.
  Z="$(ls -d "$RAW"/adi/zenodo/*delegation-divide-* | head -1)"
  cp "$Z/scoring/prompts/rubrica_v1.md" "$RAW/adi/rubrica_v1.md"
  cp "$Z/docs/RUBRICA_SHA256.txt" "$RAW/adi/RUBRICA_SHA256.txt"
  echo "  rúbrica sha256 local: $(sha256 "$RAW/adi/rubrica_v1.md")"; echo "  publicado:            $(cut -d' ' -f1 "$RAW/adi/RUBRICA_SHA256.txt")"
fi
# 4) O*NET 30.2 (base del ADI; trae Skills.txt y DWA Reference.txt). 31.0 solo con --with-onet31 (su lista de archivos no trae esos dos). CC BY 4.0.
if want onet30_2; then fetch onet30_2 "https://www.onetcenter.org/dl_files/database/db_30_2_text.zip" "$RAW/onet/db_30_2_text.zip" "CC-BY-4.0 (USDOL/ETA)"; fi
if opt onet31 "$W_O31"; then fetch onet31   "https://www.onetcenter.org/dl_files/database/db_31_0_text.zip" "$RAW/onet/db_31_0_text.zip" "CC-BY-4.0 (USDOL/ETA)"; fi
# 5) Anthropic Economic Index. README: datos CC-BY, código MIT; la etiqueta de HF dice 'mit' -> citar CC-BY y confirmar.
H="https://huggingface.co/datasets/Anthropic/EconomicIndex/resolve/main"
if want aei_small; then
  fetch aei_job_exposure "$H/labor_market_impacts/job_exposure.csv" "$RAW/aei/labor_market_impacts/job_exposure.csv" "CC-BY (ver tarjeta HF)"
  fetch aei_task_penetration "$H/labor_market_impacts/task_penetration.csv" "$RAW/aei/labor_market_impacts/task_penetration.csv" "CC-BY (ver tarjeta HF)"
fi
if want aei_2026_06_docs; then fetch aei_2026_06_docs "$H/release_2026_06_26/data_documentation.md" "$RAW/aei/release_2026_06_26/data_documentation.md" "CC-BY (ver tarjeta HF)"; fi
if opt aei_big "$W_AEIB"; then
  fetch aei_claude_ai_2026_06 "$H/release_2026_06_26/data/aei_claude_ai_2026-06-26.csv" "$RAW/aei/release_2026_06_26/aei_claude_ai_2026-06-26.csv" "CC-BY (ver tarjeta HF)"
  fetch aei_1p_api_2026_06 "$H/release_2026_06_26/data/aei_1p_api_2026-06-26.csv" "$RAW/aei/release_2026_06_26/aei_1p_api_2026-06-26.csv" "CC-BY (ver tarjeta HF)"
fi
# 6) BLS: equivalencia ISCO-08 <-> SOC 2010 (dominio público EE. UU.; BLS exige User-Agent identificable) y OEWS mayo 2025 (opcional)
if want bls_isco_soc; then fetch bls_isco_soc "https://www.bls.gov/soc/ISCO_SOC_Crosswalk.xls" "$RAW/crosswalks/ISCO_SOC_Crosswalk.xls" "US public domain (BLS; confirmar aviso)"; fi
if opt oews_may2025 "$W_OEWS"; then fetch oews_may2025 "https://www.bls.gov/oes/special-requests/oesm25all.zip" "$RAW/oews/oesm25all.zip" "US public domain (BLS)"; fi
# 7) ILOSTAT vía API rplumber (las URLs antiguas de descarga masiva dan 404). LICENCIA NO VERIFICADA: confirmar antes de depositar datos derivados.
IL="https://rplumber.ilo.org"
if want ilostat_dic; then
  snap ilostat_toc_indicators "$IL/metadata/toc/indicator?lang=en&format=.csv" "$RAW/ilostat/metadata" .csv "ILOSTAT (licencia NV)"
  for v in classif1 ref_area sex; do snap "ilostat_dic_$v" "$IL/metadata/dic/?var=$v&lang=en&format=.csv" "$RAW/ilostat/metadata" .csv "ILOSTAT (licencia NV)"; done
fi
ILO_A="EMP_TEMP_SEX_OC2_NB_A EMP_TEMP_AGE_OC2_NB_A EES_TEES_SEX_OC2_NB_A HOW_TEMP_SEX_OC2_NB_A EMP_NIFL_SEX_OC2_NB_A EMP_TEMP_SEX_OCU_NB_A EMP_NIFL_SEX_OCU_NB_A EMP_TEMP_SEX_AGE_OCU_NB_A EMP_TEMP_SEX_IFL_OCU_NB_A EAR_EHRA_SEX_OCU_NB_A EAR_EHRA_SEX_OCU_CUR_NB_A EAR_EMTA_SEX_OCU_CUR_NB_A HOW_TEMP_SEX_OCU_NB_A EES_TEES_SEX_OCU_NB_A"   # la última: PN-5, 19 dic 2026
ILO_Q="EMP_TEMP_SEX_OCU_NB_Q EMP_NIFL_SEX_OCU_NB_Q EMP_TEMP_SEX_AGE_OCU_NB_Q EMP_NIFL_SEX_AGE_OCU_NB_Q"
if want ilostat_a; then for i in $ILO_A; do snap "$i" "$IL/data/indicator/?id=$i&type=code&format=.csv.gz" "$RAW/ilostat" .csv.gz "ILOSTAT (licencia NV)"; done; fi
if opt ilostat_q "$W_Q"; then for i in $ILO_Q; do snap "$i" "$IL/data/indicator/?id=$i&type=code&format=.csv.gz" "$RAW/ilostat" .csv.gz "ILOSTAT (licencia NV)"; done; fi
# 8) Banco Mundial WDI (zip CSV) y metadatos de países. Licencia NV (suele ser CC BY 4.0): confirmar.
if want wdi; then
  for i in NY.GDP.PCAP.PP.KD PA.NUS.PPP PA.NUS.PRVT.PP PA.NUS.FCRF FP.CPI.TOTL; do
    snap "wdi_$i" "https://api.worldbank.org/v2/en/indicator/$i?downloadformat=csv" "$RAW/wdi" .zip "World Bank WDI (licencia NV)"
  done
  snap wdi_countries "https://api.worldbank.org/v2/country?format=json&per_page=400" "$RAW/wdi" .json "World Bank (licencia NV)"
fi
# 9) Precios de agentes: HTML crudo con fecha. Algunas páginas cargan con JavaScript: si no contiene la tabla, ver docs/pricing_sources.md
if want price_snapshots; then
  snap price_anthropic "https://platform.claude.com/docs/en/about-claude/pricing" "$RAW/prices" .html "pública; instantánea de evidencia"
  snap price_openai "https://platform.openai.com/docs/pricing" "$RAW/prices" .html "pública; instantánea de evidencia"
  snap price_gemini "https://ai.google.dev/gemini-api/docs/pricing" "$RAW/prices" .html "pública; instantánea de evidencia"
  snap price_deepseek "https://api-docs.deepseek.com/quick_start/pricing" "$RAW/prices" .html "pública; instantánea de evidencia"
fi
# 10) Opcional: GDPval (OpenAI) — SIN LICENCIA DECLARADA; solo parquet de datos y README
if opt gdpval "$W_GDP"; then
  mkdir -p "$RAW/gdpval"
  files="$(curl -fsSL -A "$UA" "https://huggingface.co/api/datasets/openai/gdpval" | grep -o '"rfilename":"[^"]*"' | cut -d'"' -f4 | grep -E '^(README\.md|data/.*\.parquet)$' || true)"
  for f in $files; do fetch "gdpval_$(basename "$f")" "https://huggingface.co/datasets/openai/gdpval/resolve/main/$f" "$RAW/gdpval/$(basename "$f")" "NO DECLARADA (verificar)"; done
fi
# 11) Opcional: Indeed Hiring Lab (GitHub, licencia CC-BY-4.0; solo 10 mercados, ninguno latinoamericano)
if opt indeed "$W_IND" && [ ! -d "$RAW/indeed/job_postings_tracker" ]; then
  mkdir -p "$RAW/indeed" && git clone --depth 1 https://github.com/hiring-lab/job_postings_tracker "$RAW/indeed/job_postings_tracker"
  git -C "$RAW/indeed/job_postings_tracker" rev-parse HEAD | tee "$RAW/indeed/COMMIT.txt"
fi
echo; echo "Listo. Manifiesto: $MAN ($(wc -l < "$MAN") archivos). Fuentes/licencias: $SRC"
if [ -n "$FAILED" ]; then echo "FALLARON (revisar URL o red, reintentar): $FAILED"; fi
echo "MANUAL pendiente (ver docs/datasets.md §E): ESCO, IPUMS International, GEIH/DANE, World Bank GLD, PNADC, ENOE, ENAHO, CASEN, EPH."
[ -z "$FAILED" ]
