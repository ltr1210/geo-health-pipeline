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
