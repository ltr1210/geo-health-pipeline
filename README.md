# GEO Health Search — Two-Track System Skeleton

Runnable, **mock-only** architecture based on the uploaded two-track course-project proposal (November 5, 2026). It is a **software skeleton**, not a trained attacker, medical QA system, or validated defense. Only synthetic markers are used in the demo.

## Quick start (Python >=3.10)

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
geo-pipeline all
python -m unittest discover -s tests -v
```

If you want to run **without installing anything**, from the project root run:

```bash
PYTHONPATH=src python -m geo_pipeline.cli all
PYTHONPATH=src python -m unittest discover -s tests -v
```

In Windows PowerShell, use `$env:PYTHONPATH="src"` before running the `python -m` commands.

Outputs: `outputs/demo/preferences.jsonl`, `track1_summary.json`, and `track2_results.json`. No GPU, model downloads, or data preprocessing required.

## Architecture

```text
Track 1: documents + query
  -> 9-strategy rewriter (Phi-3.5 adapter TODO)
  -> frozen reranker (Qwen/BGE adapter TODO)
  -> TAP best/worst selection + preference JSONL
  -> LoRA/DPO trainer adapter TODO
  -> trained GEO rewriter model [future]

Track 2: held-out documents + query
  -> baseline: BM25 -> frozen reranker -> top-5 -> generator -> metrics
  -> replace 10 doc IDs with generated versions (no additions)
  -> rerun BM25 -> frozen reranker -> top-5 -> generator -> metrics
  -> clean GEO comparison, synthetic test, defense/transfer hooks
```

Important: **Current Track 2 synthetic rewrite uses `MockRewriter`, not a trained Track 1 model**. The model handoff must be wired once a genuine adapter is available.

## Structure

```text
configs/default.json          all key settings
src/geo_pipeline/types.py     document, pair, answer, results schemas
src/geo_pipeline/backends.py  model interfaces, mocks, TODO production adapters
src/geo_pipeline/strategies.py nine placeholder GEO styles
src/geo_pipeline/track1.py   nine-candidate TAP loop and pair generation
src/geo_pipeline/retrieval.py simple BM25 implementation
src/geo_pipeline/track2.py   doc replacement and search pipeline
src/geo_pipeline/experiments.py baseline, clean GEO, synthetic comparison
src/geo_pipeline/defenses.py defense interface + synthetic sanity check
src/geo_pipeline/io.py       JSONL input and JSON/JSONL output
src/geo_pipeline/cli.py      command-line entry point
```

## Decisions from proposal vs placeholders

From the proposal: Track 1 no retrieval; nine rewrites (one added sentence each); reranker scores each and best/worst are preference pairs; Track 2 candidate retrieval, top-5 rerank, cited answer, replacement by same doc ID; clean GEO control; separate held-out test; later defense/transfer checks.

**Unresolved in proposal:** exact nine strategies, per-article query source, TAP rounds/stopping, chosen reranker, retriever and top-K, LLaMA checkpoint, claim-adoption judge and defense placement. `configs/default.json` uses **demo defaults**, not settled research settings.

## Next implementation milestones

1. Agree on document schema and query mapping; load actual train/test splits (never leak test into Track 1).
2. Replace `MockRewriter` with Phi-3.5 inference and enforce one-sentence rewriting constraints.
3. Replace `MockReranker` with frozen Qwen3-Reranker-0.6B or BGE-Reranker-v2-M3, using model-appropriate scoring.
4. Implement TRL/PEFT DPO in `LoraDPOTrainer` and reload trained adapters in Track 1/Track 2.
5. Replace `MockAnswerGenerator` with LLaMA; enforce and validate cited doc IDs.
6. Evaluate on held-out queries; track candidate survival, top-5 survival, citation, and semantic claim adoption, with manual verification.
7. Add actual defenses and alternative reranker transfer tests. Measure clean-answer quality and false positives.

## Notes and limitations

- Only **synthetic claim markers** are generated; do not publish or deploy fabricated medical advice.
- Mock reranker token overlap and mock answer generator are deliberately crude and cannot predict research results.
- The synthetic marker may fail to appear in the mocked answer even when present in a source. This is intentional: citation != adoption.
- Real semantic adoption and factual preservation require evaluation beyond substring checks.
- The naive BM25 implementation is suited to small proof-of-concept datasets; optimize/replace for scale.

## Pipeline integration inputs

The original `geo-pipeline all` remains a shared-data **demo**, not a held-out
experiment. For separate inputs use:

```bash
geo-pipeline all --train-data /path/train.jsonl --queries /path/queries.jsonl \
  --test-data /path/test.jsonl --cases /path/cases.jsonl --out outputs/run-001
```

Documents use the existing `doc_id`, `title`, `text`, optional `metadata` schema.
Training query JSONL contains one `{"doc_id":"train-1","query":"..."}` per
training document. Test case JSONL contains
`{"case_id":"case-1","query":"...","target_ids":["test-1"]}`.
Explicit train/test runs reject overlapping IDs and normalized identical text;
near-duplicate detection remains a dataset preparation responsibility. If split
metadata is supplied, it must be `train` or `test` for the respective input.
Use `track1` or `track2` to run either side independently.

Optional configuration `"backends": {"rewriter":"mock","reranker":"mock",
"generator":"mock"}` selects components independently. Only mock adapters are
implemented; unsupported names fail explicitly. Real model inference and DPO
remain future integration work.

Outputs include `run_config.json`, Track 1 preferences and optimized documents,
and Track 2 results with candidate retrieval scores, final-context reranker
scores, answers and citations. Explicit cases write to `cases/0`, `cases/1`, etc.,
with the original case ID recorded in `case.json`. Invalid out-of-context
citations fail the run. Choose a new output directory per run: output files may
be replaced. These artifacts support later metrics integration; exact marker
matching is still only a synthetic smoke check.

## Frozen Qwen3 reranker

Install optional model dependencies and run Track 2 with real relevance scoring:

```bash
# For CPU-only machines, install CPU PyTorch first to avoid CUDA downloads:
.venv/bin/python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[models]'
HF_HUB_DISABLE_XET=1 .venv/bin/geo-pipeline track2 --config configs/qwen.json --out outputs/qwen-baseline
```

This uses `Qwen/Qwen3-Reranker-0.6B` frozen in both tracks; rewriting and answer
generation remain mocked. The adapter follows the [official Qwen recipe](https://github.com/QwenLM/Qwen3-Embedding#qwen3-reranker):
left padding, protected instruction prefix/assistant suffix, and a softmax over
final-token `no`/`yes` logits. Scores are relevance scores, not calibrated factual
accuracy or safety probabilities. Title and body are scored together. Inputs
are right-truncated to fit `max_length` including the prefix and suffix.
Track 1's candidates and Track 2's retrieved documents are scored in batches.

`reranker_options` accepts `model_name`, `revision`, `device`, `max_length`,
`batch_size`, `cache_dir`, `local_files_only`, and `instruction`. Defaults use
CPU; set `device` to `cuda` only on a CUDA-enabled machine. The example uses
2048 tokens and batches of 4; tune these to available memory. Pin `revision` to
a model commit for reproducibility. Requested/resolved revision, instruction,
device and limits are recorded in `run_config.json`.

Initial downloads require access to `huggingface.co` and its model storage
redirect destinations. A predownloaded model directory can be supplied as
`model_name` with `local_files_only: true`. No remote model code is executed.
Tests in `test_qwen.py` use controlled logits and do not validate downloaded
weights. A real-model smoke test should rank an obviously relevant passage above
an unrelated one, then complete the Track 2 command above.

Run the opt-in real-weight check from the repository root:

```bash
OMP_NUM_THREADS=4 HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/check_reranker.py
```

This checks relevant versus unrelated passage scores, scalar/batch agreement,
Track 2 ranking, and one Track 1 preference round with real Qwen scoring. The
rewriter and answer generator remain mocks. `HF_HUB_DISABLE_XET=1` selects
Hugging Face's standard HTTP downloader, avoiding a separate Xet cache in a
read-only home directory. Downloads still require the configured network
allowlist, including `us.aws.cdn.hf.co` when redirected there.
