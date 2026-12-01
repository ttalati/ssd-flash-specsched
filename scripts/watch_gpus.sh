#!/usr/bin/env bash
# Print GPU 1–7 occupancy every 30 seconds in Pacific local time.
# A GPU is "in use" when it has allocated memory or nonzero utilization.

set -u

format_list() {
  if (($# == 0)); then
    printf 'none'
    return
  fi
  local first=1
  for item in "$@"; do
    if ((first)); then
      first=0
    else
      printf ', '
    fi
    printf '%s' "$item"
  done
}

while :; do
  timestamp=$(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S %Z')
  if ! snapshot=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
      --format=csv,noheader,nounits 2>&1); then
    printf '%s | GPU status unavailable: %s\n' "$timestamp" "$snapshot"
    sleep 30
    continue
  fi

  in_use=()
  free=()
  unknown=()
  for gpu_id in {1..7}; do
    row=$(awk -F, -v gpu_id="$gpu_id" '
      {
        gsub(/[[:space:]]/, "", $1)
        if ($1 == gpu_id) {
          gsub(/[[:space:]]/, "", $2)
          gsub(/[[:space:]]/, "", $3)
          print $2 "," $3
          exit
        }
      }
    ' <<< "$snapshot")

    if [[ -z "$row" ]]; then
      unknown+=("$gpu_id")
      continue
    fi

    IFS=, read -r memory_mb utilization <<< "$row"
    if [[ ! "$memory_mb" =~ ^[0-9]+$ || ! "$utilization" =~ ^[0-9]+$ ]]; then
      unknown+=("$gpu_id")
    elif ((memory_mb > 0 || utilization > 0)); then
      in_use+=("$gpu_id")
    else
      free+=("$gpu_id")
    fi
  done

  printf '%s | IN USE: %s | FREE: %s | UNKNOWN: %s\n' \
    "$timestamp" "$(format_list "${in_use[@]}")" \
    "$(format_list "${free[@]}")" "$(format_list "${unknown[@]}")"
  sleep 30
done
