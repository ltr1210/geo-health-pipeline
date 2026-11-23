#!/bin/bash
# Run (or resume) a Track 1 TAP job until it finishes.
#
#   bash scripts/run_tap.sh                       # defaults below; rerun the same command to resume
#   CONFIG=configs/tap_score.json DATA=data/tap/v2 OUT=outputs/tap-v2 BATCH=100 STOP_AFTER=25 bash scripts/run_tap.sh
#   DATA=data/tap/v1 OUT=outputs/tap-v1 bash scripts/run_tap.sh   # the doc-first v1 run (stopped after batch 6)
#   bash scripts/run_tap.sh                                         # the question-visible v2 run (stopped after batch 8)
#   CONFIG=configs/tap_topic.json DATA=data/tap/v3 OUT=outputs/tap-v3 bash scripts/run_tap.sh   # topic prompts (v3, the full run)
#
# - Question-first inputs (select_by_retrieval.py; selection.json has "question_first": true) keep their questions.
#   Doc-first inputs (get_corpus.py tap) get theirs from the Qwen reranker the first time (assign_questions.py).
# - One caffeinate -i, held from start to end, keeps the Mac from idle sleep (no system setting is changed). With
#   a caffeinate per process, the Mac idle-slept in the moment between two processes when nobody was using it.
#   If the Mac sleeps anyway (lid closed), the job pauses and continues on wake.
# - Every finished document is written to disk before the next one starts, so after a crash, a kill or a reboot
#   the same command continues where it stopped. A crash is retried automatically after 60 seconds.
# - On MPS the Python process's memory grows by about 170 MB per document (17 GB after 100 documents pushed a
#   36 GB Mac into swap and slowed Phi from 5.4 to 8.7 s per sentence), so the process stops after STOP_AFTER
#   documents, and after scoring a batch (exit code 3), and the next one starts at once with fresh memory.
#   STOP_AFTER=0 turns this off.
# - Each process has its own timestamped log in $OUT/logs/; attempts.log lists them with their exit codes.
set -u
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/tap_score.json}
DATA=${DATA:-data/tap/v2}
OUT=${OUT:-outputs/tap-v2}
BATCH=${BATCH:-100}
TRIES=${TRIES:-20}
STOP_AFTER=${STOP_AFTER:-25}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT/logs"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
caffeinate -i -w $$ &   # no idle sleep until this script exits, restarts included

# Question assignment keeps its scores per topic (question_scores.jsonl), so a retry continues where it stopped.
QFIRST=0
grep -q '"question_first": true' "$DATA/selection.json" 2>/dev/null && QFIRST=1
for i in $(seq 1 3); do
  [ "$QFIRST" -eq 1 ] && break
  [ -f "$DATA/queries_bm25.jsonl" ] && break
  LOG="$OUT/logs/assign-questions-$(date +%Y%m%d-%H%M%S).log"
  echo "$(date '+%F %T') assigning answerable questions (try $i) -> $LOG" | tee -a "$OUT/logs/attempts.log"
  if "$PY" -I scripts/assign_questions.py --config "$CONFIG" --tap "$DATA" > "$LOG" 2>&1; then
    break
  fi
  echo "$(date '+%F %T') question assignment failed, see $LOG" | tee -a "$OUT/logs/attempts.log"
  sleep 30
done
if [ "$QFIRST" -eq 0 ] && [ ! -f "$DATA/queries_bm25.jsonl" ]; then
  echo "$(date '+%F %T') question assignment did not finish; not starting the run" | tee -a "$OUT/logs/attempts.log"
  exit 1
fi

STOP_ARGS=""
[ "$STOP_AFTER" -gt 0 ] && STOP_ARGS="--stop-after $STOP_AFTER"
n=0; fails=0
while :; do
  n=$((n + 1))
  LOG="$OUT/logs/run-$(date +%Y%m%d-%H%M%S).log"
  echo "$(date '+%F %T') attempt $n -> $LOG" | tee -a "$OUT/logs/attempts.log"
  "$PY" -m geo_pipeline.cli track1 --config "$CONFIG" --train-data "$DATA/train.jsonl" \
    --queries "$DATA/queries.jsonl" --out "$OUT" --batch-size "$BATCH" $STOP_ARGS > "$LOG" 2>&1
  code=$?
  if [ "$code" -eq 3 ]; then   # stopped on purpose (STOP_AFTER documents or a scored batch); all on disk
    echo "$(date '+%F %T') attempt $n paused on purpose ($STOP_AFTER documents or a scored batch); next process starts fresh" \
      | tee -a "$OUT/logs/attempts.log"
    continue
  fi
  echo "$(date '+%F %T') attempt $n exit $code" | tee -a "$OUT/logs/attempts.log"
  [ "$code" -eq 0 ] && exit 0
  # A refused run (changed settings or inputs, missing files) will not succeed by retrying.
  if grep -q -E "different settings|without a resume state|would not produce|not found|usage:" "$LOG"; then
    echo "$(date '+%F %T') refused, not retrying; see $LOG" | tee -a "$OUT/logs/attempts.log"
    exit "$code"
  fi
  fails=$((fails + 1))
  if [ "$fails" -ge "$TRIES" ]; then
    echo "$(date '+%F %T') $fails failed attempts; giving up" | tee -a "$OUT/logs/attempts.log"
    exit 1
  fi
  sleep 60
done
