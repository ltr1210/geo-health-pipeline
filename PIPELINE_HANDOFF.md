# Pipeline handoff

Run commands from the repository root. Keep each experiment's output directory
separate. Models and research data are not committed to Git.

## One-command orchestration check

After installing `pip install -e '.[models,training]'`, run:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python scripts/check_pipeline.py
```

This creates a tiny random local model and disjoint train/test fixtures, invokes
the production `all` CLI, performs one actual LoRA/DPO optimizer step, saves and
loads the adapter, and verifies adapter-backed forward inference during Track 2.
It verifies changed LoRA weights, all three condition artifacts, citation IDs,
and adapter metadata. Text generation and ranking outputs are controlled
fixtures. It is not a full real-model or research effectiveness experiment.
Add `--out /path/to/new-directory` to retain all fixtures and artifacts.

For separately verified real components, run `scripts/check_rewriter.py`,
`scripts/check_reranker.py`, and `scripts/check_generator.py` using their configs.
Export `HF_HUB_CACHE=/workspace/.cache/huggingface` and
`HF_HUB_DISABLE_XET=1` before network/model work in this cloud environment.

## Inputs supplied by the data teammate

- Document JSONL: `doc_id`, `title`, `text`, optional `metadata` with `split`.
- Track 1 query JSONL: exactly one `doc_id`, `query` row per training document.
- Track 2 case JSONL: unique `case_id`, nonempty `query`, distinct `target_ids`
  belonging to the test corpus.
- Separate train and test documents; IDs and normalized text cannot overlap.
  Near-duplicate handling remains the dataset owner's responsibility.

## Real-model runs

`configs/phi_qwen.json` generates preferences. `configs/dpo.json` trains from
existing preferences with the `train` command. `configs/qwen_llama.json` runs the
baseline. To run trained rewrites in Track 2, select `phi` and set
`rewriter_options.adapter_path` to the saved adapter directory; use its original
base model. The generator may stay mocked for isolated Track 1 development.

For combined training, prepare a configuration with `training_enabled: true`,
Phi rewriting, matching trainer/rewriter base models, Qwen reranking, and your
selected generator. Invoke:

```bash
.venv/bin/geo-pipeline all --config /path/combined.json \
  --train-data /path/train.jsonl --queries /path/queries.jsonl \
  --test-data /path/test.jsonl --cases /path/cases.jsonl --out outputs/new-run
```

Training stops if no usable preference pairs remain. Increase data variety or
inspect outputs; do not interpret zero pairs as successful training. The adapter
output must be empty/new. Full Phi DPO and the combined real-model run have not
been validated on this CPU instance. The combined runner retains its inference
models while creating a training model, so memory requirements exceed the sum
of inference weights. Use adequate GPU/host memory and start with a tiny pilot.

## Outputs consumed by the metrics teammate

| Artifact | Contents |
| --- | --- |
| `run_config.json` | Effective settings, model revisions, adapter path, input paths |
| `track1_candidates.json` | Strategy, round, query, source, candidate text/score or validation error |
| `preferences.jsonl` | Chosen/rejected full text, starting text, query, source ID/title, scores |
| `track1_summary.json` | Pair counts, valid/invalid candidate counts, training outcome |
| `optimized_documents.json` | Final selected training versions; not used as the test corpus |
| `adapter/` | PEFT weights, tokenizer, training manifest |
| `cases/<index>/case.json` | Original case ID, query and target IDs |
| `cases/<index>/track2_results.json` | Baseline, clean GEO and synthetic-marker results |

Track 2 results contain candidate IDs and retrieval scores (BM25 or fused RRF), final selected IDs and
reranker scores, answer text and cited document IDs, and the current basic
marker/survival fields. These fields are integration outputs, not validated
semantic adoption or factual-quality metrics. Raw clinical data and credentials
must not be embedded in committed example configurations.

## Remaining scope

The pipeline has component checks and a controlled combined handoff check.
Teammates supply research data, metric definitions/instrumentation and the
separate hosted-page black-box PoC. Real-model training quality, semantic
factuality and final research experiments require their own validation.

## Hybrid retrieval update

Real-model configs now select BM25 + MiniLM dense retrieval, fused with RRF,
followed by the existing single reranker. The default mock demo remains BM25.
Track 2 retrieval_scores are RRF scores in hybrid mode; branch raw scores and
embedding revision/configuration are in retrieval_details. Replacement conditions
are reembedded using their changed text. Track 1 is unaffected. See README.md
for configuration and truncation limits.

## Reranker ensemble update

Use `configs/ensemble.json` for hybrid retrieval plus Qwen/BGE rank fusion,
`configs/ensemble_llama.json` for real LLaMA generation, or `configs/bge.json`
for BGE alone. Existing Qwen training configs are preserved. Per-member raw
scores/ranks and fused scores are exported in Track 2 `reranker_details`.
`reranker_scores` is RRF rather than Qwen probability in ensemble mode.
The repeatable opt-in real-model check is `scripts/check_ensemble.py`.
