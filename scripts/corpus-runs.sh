#!/usr/bin/env bash
# The training runs of the scaling and tokenizer study (issue 903), one after another.
# Safe to start again after an interruption: finished runs are skipped, stopped ones resumed.
#
#   bash scripts/corpus-runs.sh
#
# Every run: 5.0M tokens (2,442 steps of 16 × 128), the Shakespeare baseline's
# hyperparameters, the WebAssembly SIMD backend.
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=2442
COMMON=(--steps $STEPS --batch 16 --seq 128 --lr 0.003 --min-lr-ratio 0.1 --warmup 100 --wd 0.1
  --clip 1 --eval-every 250 --eval-batches 20 --ckpt-every 500 --keep-last 2 --print-every 250
  --backend wasm)
# name  vocab  layers  d_model
RUNS=(
  "gb-4k-L4-d128 4k 4 128"
  "gb-2k-L4-d128 2k 4 128"
  "gb-8k-L4-d128 8k 4 128"
  "gb-4k-L2-d128 4k 2 128"
  "gb-4k-L6-d128 4k 6 128"
  "gb-4k-L4-d64 4k 4 64"
  "gb-4k-L4-d192 4k 4 192"
)
step_of() { # the step of a run's latest checkpoint, or nothing
  local dir="checkpoints/$1"
  [ -f "$dir/latest" ] || return 0
  node -e "console.log(require('./$dir/'+require('fs').readFileSync('$dir/latest','utf8').trim()+'/meta.json').training.step)"
}
for spec in "${RUNS[@]}"; do
  read -r name vocab layers dmodel <<<"$spec"
  step=$(step_of "$name")
  if [ "$step" = "$STEPS" ]; then echo "== $name: done"; continue; fi
  if [ -n "$step" ]; then
    echo "== $name: resuming at step $step"
    pnpm -s train --resume "checkpoints/$name" --backend wasm
  else
    echo "== $name: starting"
    pnpm -s train --data "data/prepared/gutenberg-corpus-$vocab" --run "$name" \
      --layers "$layers" --d-model "$dmodel" "${COMMON[@]}"
  fi
done
echo "== all runs done"
