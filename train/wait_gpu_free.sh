#!/usr/bin/env bash
# Block until no other process holds the GPU, then return. The host's iGPU is
# shared with other jobs (another agent's YOLO training, for one); two
# trainings on it slow each other and can run out of shared memory.
#
#   bash train/wait_gpu_free.sh [--quiet-checks N] [--interval S]
#
# "Holds the GPU" = has /dev/kfd (ROCm compute) or an NVIDIA device open. The
# GPU counts as free after N consecutive checks (default 3, 60 s apart) see no
# such process. Processes of this script's own session are ignored.
set -euo pipefail
QUIET=3
INTERVAL=60
while (( $# )); do
  case "$1" in
    --quiet-checks) QUIET="$2"; shift 2 ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    *) echo "usage: $0 [--quiet-checks N] [--interval S]" >&2; exit 2 ;;
  esac
done

gpu_users() {
  local own_sid p sid
  own_sid=$(ps -o sid= -p $$ | tr -d ' ')
  for p in /proc/[0-9]*; do
    [[ -r "$p/fd" ]] || continue
    if ls -l "$p/fd" 2>/dev/null | grep -qE -- '-> /dev/(kfd|nvidia[0-9]+)$'; then
      sid=$(ps -o sid= -p "${p#/proc/}" 2>/dev/null | tr -d ' ')
      [[ "$sid" == "$own_sid" ]] && continue
      echo "${p#/proc/} $(tr '\0' ' ' < "$p/cmdline" 2>/dev/null | cut -c1-80)"
    fi
  done
}

quiet=0
announced=""
while (( quiet < QUIET )); do
  users=$(gpu_users)
  if [[ -z "$users" ]]; then
    quiet=$((quiet + 1))
  else
    quiet=0
    first=$(head -1 <<<"$users")
    if [[ "$first" != "$announced" ]]; then
      echo "$(date -Is) GPU busy, waiting: $first ($(wc -l <<<"$users") processes)"
      announced="$first"
    fi
  fi
  (( quiet < QUIET )) && sleep "$INTERVAL"
done
echo "$(date -Is) GPU free for $QUIET checks"
