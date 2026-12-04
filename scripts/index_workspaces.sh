#!/usr/bin/env bash
set -euo pipefail
root="${1:-workspaces}"
out="${2:-results/stage1}"
mkdir -p "$out"
[[ ! -e "$out/index_wall_seconds.csv" ]] || { echo "Existing cost file; use fresh output"; exit 1; }
for role in all staff engineering finance management; do
  dir="$root/$role"
  [[ -f "$dir/settings.yaml" ]] || { echo "Initialize/configure $dir first"; exit 1; }
  [[ ! -d "$dir/output" ]] || { echo "Refusing to overwrite $dir/output; use fresh root"; exit 1; }
done
printf 'role,wall_seconds,output_kib\n' > "$out/index_wall_seconds.csv"
for role in all staff engineering finance management; do
  dir="$root/$role"
  start=$(date +%s)
  graphrag index --root "$dir" --no-cache > "$out/index_$role.log" 2>&1
  end=$(date +%s)
  size=$(du -sk "$dir/output" | cut -f1)
  printf '%s,%s,%s\n' "$role" "$((end-start))" "$size" >> "$out/index_wall_seconds.csv"
done
