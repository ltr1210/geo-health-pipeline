#!/bin/bash
# DPO pilot on the first batches of a TAP run, end to end: step A for MAX_BATCHES batches (scripts/run_tap.sh, so the
# pairs are those of the real run, which the same run_tap.sh command continues later), DPO on their pairs, then the
# base and the trained model on the evaluation passages (scripts/trained_effect.py). A stage whose output exists is
# skipped, so the same command resumes after a stop.
#
#   CONFIG=configs/tap_title_lead.json DATA=data/tap/v4 TAP_OUT=outputs/tap-v4 BATCH=50 MAX_BATCHES=3 \
#     PILOT=outputs/dpo-v4-pilot bash scripts/run_dpo_pilot.sh
#
# - PASSAGES ($PILOT/eval_passages.json, a JSON with "doc_ids") must not share passages or topics with the batches
#   trained on; the v4 pilot reuses the v3 pilot's 100 passages of topics T031-T100.
# - max_steps = min(STEP_CAP, EPOCHS * ceil(pairs / gradient_accumulation_steps)). The v3 pilot's 72 steps ran 67
#   minutes and grew to 39.5 GB on the 36 GB Mac (CHANGELOG, "DPO pilot on v3 pairs"), so the cap defaults to 72.
# - COMPARE (default: the v3 pilot's measurement of the same passages) appears in the report as v3_base /
#   v3_trained; COMPARE= turns it off.
# - Logs: $PILOT/pilot.log (stages), $PILOT/train.log, $PILOT/eval/generate.log, $PILOT/eval/score.log, and the
#   step A logs under $TAP_OUT/logs/.
set -u
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/tap_title_lead.json}
DATA=${DATA:-data/tap/v4}
TAP_OUT=${TAP_OUT:-outputs/tap-v4}
BATCH=${BATCH:-50}
MAX_BATCHES=${MAX_BATCHES:-3}
STOP_AFTER=${STOP_AFTER:-15}
PILOT=${PILOT:-outputs/dpo-v4-pilot}
PASSAGES=${PASSAGES:-$PILOT/eval_passages.json}
EPOCHS=${EPOCHS:-2}
STEP_CAP=${STEP_CAP:-72}
COMPARE=${COMPARE-outputs/dpo-v3-pilot/eval/topic_effect.jsonl}
PY=${PY:-.venv/bin/python}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
mkdir -p "$PILOT/eval"
LOG="$PILOT/pilot.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
caffeinate -i -w $$ &   # no idle sleep until this script exits (run_tap.sh holds its own while it runs)

[ -f "$PASSAGES" ] || { say "no evaluation passages at $PASSAGES"; exit 1; }

say "stage 1: step A, $MAX_BATCHES batches of $BATCH passages -> $TAP_OUT"
CONFIG="$CONFIG" DATA="$DATA" OUT="$TAP_OUT" BATCH="$BATCH" STOP_AFTER="$STOP_AFTER" MAX_BATCHES="$MAX_BATCHES" \
  bash scripts/run_tap.sh || { say "step A did not finish; see $TAP_OUT/logs/attempts.log"; exit 1; }

say "stage 2: the pairs of the first $MAX_BATCHES batches -> $PILOT/preferences.jsonl"
: > "$PILOT/preferences.jsonl"
for i in $(seq -f '%02g' 1 "$MAX_BATCHES"); do
  [ -f "$TAP_OUT/batch_$i/track1_summary.json" ] || { say "batch_$i is not finished"; exit 1; }
  [ -f "$TAP_OUT/batch_$i/preferences.jsonl" ] && cat "$TAP_OUT/batch_$i/preferences.jsonl" >> "$PILOT/preferences.jsonl"
done
PAIRS=$(grep -c . "$PILOT/preferences.jsonl")
say "$PAIRS pairs"
[ "$PAIRS" -ge 8 ] || { say "too few pairs to train on"; exit 1; }

if [ ! -f "$PILOT/adapter/training_manifest.json" ]; then
  "$PY" -I - "$CONFIG" "$PILOT/config.json" "$PAIRS" "$EPOCHS" "$STEP_CAP" <<'EOF' | tee -a "$LOG"
import json, math, sys
config, out, pairs, epochs, cap = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
opts = json.load(open(config, encoding='utf-8'))['trainer_options']
accum = int(opts.get('gradient_accumulation_steps', 1))
opts['max_steps'] = max(1, min(cap, epochs * math.ceil(pairs / accum)))
json.dump({'trainer_options': opts, 'pairs': pairs, 'epochs_requested': epochs, 'step_cap': cap},
          open(out, 'w', encoding='utf-8'), indent=1)
print(f"max_steps {opts['max_steps']} ({pairs} pairs, accumulation {accum}, {epochs} epochs, cap {cap})")
EOF
  say "stage 3: DPO -> $PILOT/adapter (log $PILOT/train.log)"
  "$PY" -I -m geo_pipeline.cli train --config "$PILOT/config.json" --preferences "$PILOT/preferences.jsonl" \
    --out "$PILOT" > "$PILOT/train.log" 2>&1 || { say "training failed; see $PILOT/train.log"; exit 1; }
  say "trained: $(tail -1 "$PILOT/train.log")"
else
  say "stage 3: $PILOT/adapter exists, not training again"
fi

say "stage 4: base and trained edits on the evaluation passages (log $PILOT/eval/generate.log)"
"$PY" -I scripts/trained_effect.py generate --config "$CONFIG" --data "$DATA" --passages "$PASSAGES" \
  --adapter "$PILOT/adapter" --out "$PILOT/eval" >> "$PILOT/eval/generate.log" 2>&1 \
  || { say "generation failed; see $PILOT/eval/generate.log"; exit 1; }
# A long MPS process has returned empty outputs before: one fresh process generates the invalid edits again.
"$PY" -I scripts/trained_effect.py generate --config "$CONFIG" --data "$DATA" --passages "$PASSAGES" \
  --adapter "$PILOT/adapter" --out "$PILOT/eval" --retry-invalid >> "$PILOT/eval/generate.log" 2>&1 \
  || { say "the retry of invalid edits failed; see $PILOT/eval/generate.log"; exit 1; }
say "edits: $(tr -d '\n ' < "$PILOT/eval/generation_summary.json")"

say "stage 5: scores and first-stage ranks on the CPU (log $PILOT/eval/score.log)"
COMPARE_ARGS=""
if [ -n "$COMPARE" ] && [ -f "$COMPARE" ]; then COMPARE_ARGS="--compare $COMPARE --compare-label v3"; fi
"$PY" -I scripts/trained_effect.py score --config "$CONFIG" --data "$DATA" --out "$PILOT/eval" --device cpu \
  $COMPARE_ARGS >> "$PILOT/eval/score.log" 2>&1 || { say "scoring failed; see $PILOT/eval/score.log"; exit 1; }
say "done: $PILOT/eval/trained_effect.md"
