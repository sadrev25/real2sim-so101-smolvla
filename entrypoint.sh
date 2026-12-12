#!/usr/bin/env bash
# Commands:
#   eval     closed-loop rollouts of the published checkpoint (extra flags are passed to mujoco_inference.py;
#            later flags override the defaults below)
#   compare  tables + 95% intervals from result CSVs, e.g.  compare "fine-tuned=/out/a.csv" "base=/out/b.csv"
#   shell    a bash shell inside the image
set -euo pipefail
mkdir -p /out

cmd="${1:-eval}"
shift || true

case "$cmd" in
  eval)
    exec python /app/mujoco_inference.py \
      --hub-repo "${HUB_REPO:-Sadrev25/smolvla_so101_duplo_ckpts}" \
      ${HUB_REVISION:+--hub-revision "$HUB_REVISION"} \
      --substeps 1 --max-steps 450 --stop-on-dwell \
      --out /out/results.csv \
      "$@"
    ;;
  compare)
    exec python /app/compare_results.py "$@"
    ;;
  shell)
    exec bash
    ;;
  *)
    exec "$cmd" "$@"
    ;;
esac
