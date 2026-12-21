#!/usr/bin/env bash
# Corre un prompt con Claude Code usando las SUSCRIPCIONES (no API).
# Uso: scripts/claude_batch.sh <modelo> <archivo_prompt> <archivo_salida> [modo_permisos]
# Rota entre cuentas si una llega al límite de uso.
set -uo pipefail
unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN
MODEL="$1"; PROMPT="$2"; OUT="$3"; MODE="${4:-acceptEdits}"
ACCOUNTS=("$HOME/.claude" "$HOME/.claude-cuenta2" "$HOME/.claude-cuenta3" "$HOME/.claude-cuenta4" "$HOME/.claude-contacto")
for dir in "${ACCOUNTS[@]}"; do
  CLAUDE_CONFIG_DIR="$dir" claude auth status 2>/dev/null | grep -q '"authMethod": *"claude.ai"' || continue
  echo "[$(date '+%F %T')] cuenta: $dir" >> "${OUT}.log"
  CLAUDE_CONFIG_DIR="$dir" claude -p --model "$MODEL" --permission-mode "$MODE" \
    --allowedTools "Bash,Read,Write,Edit,Glob,Grep,WebFetch,WebSearch" < "$PROMPT" > "$OUT" 2>> "${OUT}.log"
  rc=$?
  if [ $rc -eq 0 ] && ! grep -qiE 'usage limit|rate limit|limit reached' "$OUT"; then exit 0; fi
  echo "[$(date '+%F %T')] fallo o límite (rc=$rc), siguiente cuenta" >> "${OUT}.log"
done
echo "Todas las cuentas agotadas o fallaron" >> "${OUT}.log"; exit 1
