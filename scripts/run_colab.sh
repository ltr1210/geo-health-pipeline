#!/bin/bash
# Run one shard of the full Track 1 job (PIPELINE_HANDOFF.md, "The full run") on a CUDA machine such as Google Colab,
# and copy the output to a folder that survives the session (Google Drive) after every process.
#
#   SHARD=2/4 bash scripts/run_colab.sh
#
# Rerun the same command after a disconnect: it copies back what earlier sessions finished and continues.
# - SHARD=K/N (scripts/full_inputs.py --shard) is this machine's part of the 12,022 passages; other machines take the
#   other parts (a Mac the same way: PIPELINE_HANDOFF.md). Default 1/1 = all of them.
# - DRIVE_DIR (default /content/drive/MyDrive/geo-full) must be on mounted Google Drive; LOCAL (default /content) is the
#   working disk, and is lost with the session. The output is $LOCAL/out_KofN and its copy $DRIVE_DIR/out_KofN.
# - GEN_BATCH (default 4) sentences are generated together on the GPU. On an out-of-memory error start again with
#   GEN_BATCH=1; a different GEN_BATCH is a different run setting, so use a new DRIVE_DIR (or delete the old output).
# - Only the generation and scoring of pairs; DPO is a separate step (not prepared for this size).
set -u
cd "$(dirname "$0")/.."
SHARD=${SHARD:-1/1}
K=${SHARD%%/*}; N=${SHARD##*/}
TAG="${K}of${N}"
DRIVE_DIR=${DRIVE_DIR:-/content/drive/MyDrive/geo-full}
LOCAL=${LOCAL:-/content}
GEN_BATCH=${GEN_BATCH:-4}
BATCH=${BATCH:-100}
STOP_AFTER=${STOP_AFTER:-100}
PY=${PY:-python3}
BASE_CONFIG=${BASE_CONFIG:-configs/tap_topic.json}
INPUTS="work/tap_full_$TAG"
OUT="$LOCAL/out_$TAG"
REMOTE="$DRIVE_DIR/out_$TAG"
export HF_HUB_OFFLINE=0   # the models are downloaded in every session: nothing of it survives

if [ -z "${SKIP_GPU_CHECK:-}" ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L; then
    echo "no CUDA GPU found: in Colab choose Runtime > Change runtime type > a GPU, then run this cell again"
    exit 1
  fi
fi
mkdir -p "$REMOTE" || { echo "cannot write to $REMOTE: mount Google Drive first"; exit 1; }
mkdir -p "$OUT" work

if [ ! -f "$INPUTS/selection.json" ]; then
  "$PY" -I scripts/full_inputs.py --out "$INPUTS" --shard "$SHARD" --expect data/tap/full/reference.json || exit 1
fi

# the base configuration with a generation batch size for the GPU
CONFIG="work/tap_topic_gen$GEN_BATCH.json"
"$PY" -I - "$BASE_CONFIG" "$CONFIG" "$GEN_BATCH" <<'EOF' || exit 1
import json, sys
cfg = json.load(open(sys.argv[1], encoding='utf-8'))
if cfg['backends']['rewriter'] == 'phi':
    cfg['rewriter_options'] = {**cfg.get('rewriter_options', {}), 'generation_batch_size': int(sys.argv[3])}
json.dump(cfg, open(sys.argv[2], 'w', encoding='utf-8'), indent=1)
EOF

copy() {  # copy() SRC/ DST/: contents of SRC into DST (rsync where there is one)
  if command -v rsync >/dev/null 2>&1; then rsync -a "$1/" "$2/"; else cp -a "$1/." "$2/"; fi
}
[ -d "$REMOTE" ] && { echo "copying earlier results from $REMOTE"; copy "$REMOTE" "$OUT" || exit 1; }
if command -v rsync >/dev/null 2>&1; then SYNC="rsync -a '$OUT/' '$REMOTE/'"; else SYNC="cp -a '$OUT/.' '$REMOTE/'"; fi

echo "shard $SHARD: $("$PY" -I -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['documents'], 'passages')" "$INPUTS/selection.json"), output $OUT, copied to $REMOTE"
PY="$PY" CONFIG="$CONFIG" DATA="$INPUTS" OUT="$OUT" BATCH="$BATCH" STOP_AFTER="$STOP_AFTER" AFTER_EACH="$SYNC" \
  bash scripts/run_tap.sh
code=$?
copy "$OUT" "$REMOTE" || echo "the last copy to $REMOTE failed; run the same command again"
echo "run ended with exit code $code (0: this shard is complete)"
exit "$code"
