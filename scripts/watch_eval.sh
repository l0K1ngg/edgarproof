#!/usr/bin/env bash
# Watchdog for a long "edgarproof eval generation" run against a local llama-server.
#
# Every INTERVAL seconds it checks (1) that the eval process is alive, (2) that the progress
# file changed within STALL_MIN minutes and (3) that llama-server answers /health. On a
# crash, a stall or a dead server it restarts llama-server (when needed) and relaunches the
# eval with --resume, so finished questions are kept. It exits when the results file exists.
#
#   NAME=generation_local_v2 EVAL_ARGS="--sample 40" scripts/watch_eval.sh
#
# Settings (environment): NAME, EVAL_ARGS, OUT (results dir), STALL_MIN (default 15; or STALL_SEC),
# INTERVAL (60), LLAMA_PORT (8081), LLAMA_START_CMD, EVAL_CMD, DRY_RUN=1 (log only), ONCE=1
# (one check, then exit). Needs the EDGARPROOF_LLM_* variables exported (see
# /workspace/llm/env.sh for the local setup).
set -u
cd "$(dirname "$0")/.." || exit 1
NAME=${NAME:?set NAME, the --name of the eval run}
OUT=${OUT:-eval/results}
STALL_MIN=${STALL_MIN:-15}
STALL_SEC=${STALL_SEC:-$((STALL_MIN * 60))}
INTERVAL=${INTERVAL:-60}
ERROR_RETRIES=${ERROR_RETRIES:-2}  # extra --resume passes that retry error rows of a finished run
LLAMA_PORT=${LLAMA_PORT:-8081}
EVAL_ARGS=${EVAL_ARGS:---sample 40}
EVAL_CMD=${EVAL_CMD:-.venv/bin/edgarproof eval generation --name $NAME --out $OUT $EVAL_ARGS --resume}
LLAMA_START_CMD=${LLAMA_START_CMD:-cd /workspace/llm/llama-b13335 && exec ./llama-server -m ../Qwen3-4B-Instruct-2507-Q4_K_M.gguf -t 8 -c 16384 --cache-ram 1024 --parallel 1 --host 127.0.0.1 --port $LLAMA_PORT --alias qwen3-4b-instruct-2507 --jinja}
LLAMA_LOG=${LLAMA_LOG:-/workspace/llm/server.log}
PROGRESS="$OUT/$NAME.progress.jsonl"
RESULT="$OUT/$NAME.json"
LOG=${LOG:-logs/watch_$NAME.log}
mkdir -p "$(dirname "$LOG")" logs

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
act() { if [ "${DRY_RUN:-0}" = 1 ]; then say "DRY_RUN would: $*"; else say "do: $*"; eval "$@"; fi; }
eval_pids() { pgrep -f -- "--name $NAME( |\$)" | grep -vx "$$" || true; }
healthy() { curl -sf -m 5 "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null 2>&1; }

restart_llama() {
  act "pkill -f -- '--port $LLAMA_PORT' || true"
  [ "${DRY_RUN:-0}" = 1 ] || sleep 3
  act "(setsid nohup bash -c '$LLAMA_START_CMD' >> '$LLAMA_LOG' 2>&1 &)"
  [ "${DRY_RUN:-0}" = 1 ] && return
  for _ in $(seq 1 60); do healthy && { say "llama-server healthy again"; return; }; sleep 5; done
  say "llama-server did not become healthy within 5 min"
}

launch_eval() {
  act "(setsid nohup bash -c '$EVAL_CMD' >> 'logs/eval_$NAME.log' 2>&1 &)"
}

now=$(date +%s); last_tick=$now; baseline=$now; bad_health=0; error_retries=0
while true; do
  now=$(date +%s)
  # A gap far beyond INTERVAL means the whole box was paused (not that the eval stalled).
  if [ $((now - last_tick)) -gt $((3 * INTERVAL + 30)) ]; then
    say "clock jumped $((now - last_tick)) s (box paused?): resetting the stall timer"; baseline=$now
  fi
  last_tick=$now

  if [ -f "$RESULT" ] && [ ! -f "$PROGRESS" ]; then
    errors=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["summary"].get("errors", 0))' "$RESULT" 2>/dev/null || echo 0)
    if [ "${errors:-0}" -gt 0 ] && [ "$error_retries" -lt "$ERROR_RETRIES" ]; then
      error_retries=$((error_retries + 1))
      say "finished with $errors error row(s): retrying them with --resume ($error_retries/$ERROR_RETRIES)"
      launch_eval; baseline=$(date +%s); sleep "$INTERVAL"; continue
    fi
    say "finished: $RESULT exists (errors=$errors)"; exit 0
  fi

  mtime=$baseline; [ -f "$PROGRESS" ] && mtime=$(stat -c %Y "$PROGRESS")
  [ "$baseline" -gt "$mtime" ] && mtime=$baseline
  idle=$((now - mtime))
  done_rows=0; [ -f "$PROGRESS" ] && done_rows=$(wc -l < "$PROGRESS")

  if healthy; then bad_health=0; else bad_health=$((bad_health + 1)); fi
  pids=$(eval_pids)

  if [ -z "$pids" ]; then
    say "eval not running (rows=$done_rows): relaunching with --resume"
    healthy || restart_llama
    launch_eval; baseline=$(date +%s)
  elif [ "$bad_health" -ge 3 ]; then
    say "llama-server unhealthy for $bad_health checks: restarting it and the eval"
    act "kill $pids || true"; restart_llama; launch_eval; baseline=$(date +%s); bad_health=0
  elif [ "$idle" -gt "$STALL_SEC" ]; then
    say "no progress for $((idle / 60)) min (rows=$done_rows): restarting llama-server and the eval"
    act "kill $pids || true"; restart_llama; launch_eval; baseline=$(date +%s)
  else
    say "ok rows=$done_rows idle=${idle}s health_failures=$bad_health"
  fi
  [ "${ONCE:-0}" = 1 ] && exit 0
  sleep "$INTERVAL"
done
